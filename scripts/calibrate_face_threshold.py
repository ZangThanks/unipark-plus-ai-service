"""Hiệu chỉnh ngưỡng so khớp khuôn mặt (bước "train" của luồng khách vãng lai).

Không train lại mạng nơ-ron: SFace đã được train sẵn trên hàng triệu khuôn mặt. Việc cần làm là
chọn ngưỡng cosine phù hợp với camera/ánh sáng THẬT của bãi:
  1. Tính vector cho mọi ảnh trong dataset/faces/<nguoi>/*.jpg (thu bằng scripts/collect_faces.py)
  2. Cặp cùng người (genuine) và khác người (impostor) -> phân bố điểm cosine
  3. Với từng ngưỡng: FAR = tỉ lệ người khác bị nhận nhầm (mở cổng sai người - nguy hiểm),
     FRR = tỉ lệ đúng người bị từ chối (phải gọi bảo vệ - phiền)
  4. Chọn ngưỡng có FRR thấp nhất mà FAR <= --max-far (mặc định 0.1%); không đạt thì lấy EER

Chạy: .venv\\Scripts\\python.exe scripts\\calibrate_face_threshold.py [--max-far 0.001] [--write-env]
     Thêm --dataset-dir dataset/faces_celeb để đo trên dataset người nổi tiếng VN
     (scripts/download_celeb_faces.py) - nhiều người hơn hẳn nên FAR ước lượng tin cậy hơn.

Thí nghiệm cho bài báo (E-B, xem UniPark_/revision/ke-hoach-du-lieu-khuon-mat.md):
  Hiệu chỉnh trên DigiFace-1M (lấy mẫu cố định theo seed), đánh giá trên tập người thật KHÁC người:
    ... --dataset-dir dataset/digiface --max-identities 500 --max-per-identity 10 --seed 2026 \
        --eval-dir dataset/faces_eval --out results/eb1.json
  Chỉ đánh giá ở ngưỡng đang triển khai (không hiệu chỉnh):
    ... --dataset-dir dataset/faces_eval --threshold 0.45 --out results/eb1_045.json
  FAR/FRR in kèm khoảng tin cậy 95% Clopper-Pearson theo CẶP - các cặp của cùng một người không độc lập
  nên khoảng thật rộng hơn; số người mới là cỡ mẫu thật sự.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.collect_faces import build_service  # noqa: E402

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DATASET_DIR = ROOT / "dataset" / "faces"
MIN_PEOPLE = 2
MIN_IMAGES_PER_PERSON = 5


IMAGE_PATTERNS = ("*.jpg", "*.jpeg", "*.png")


def select_files(
    dataset_dir: Path,
    max_identities: int | None = None,
    max_per_identity: int | None = None,
    seed: int = 0,
) -> dict[str, list[Path]]:
    """Chọn thư mục người và ảnh của từng người. Lấy mẫu ngẫu nhiên theo seed để chạy lại ra đúng
    cùng một tập (DigiFace-1M có hơn 100 nghìn người - không dùng hết)."""
    rng = random.Random(seed)
    people = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
    if max_identities is not None and len(people) > max_identities:
        people = sorted(rng.sample(people, max_identities))
    selected: dict[str, list[Path]] = {}
    for person_dir in people:
        files = sorted({f for pattern in IMAGE_PATTERNS for f in person_dir.glob(pattern)})
        if max_per_identity is not None and len(files) > max_per_identity:
            files = sorted(rng.sample(files, max_per_identity))
        selected[person_dir.name] = files
    return selected


def load_embeddings(selected: dict[str, list[Path]], service=None) -> dict[str, list[np.ndarray]]:
    service = service or build_service()
    people: dict[str, list[np.ndarray]] = {}
    for name, files in selected.items():
        vectors = []
        skipped = 0
        for image_path in files:
            result = service.analyze(image_path.read_bytes())
            if result.ok and result.embedding:
                vectors.append(np.asarray(result.embedding, dtype=np.float32))
            else:
                skipped += 1
        print(f"  {name}: {len(vectors)} ảnh dùng được, bỏ {skipped}")
        if len(vectors) >= MIN_IMAGES_PER_PERSON:
            people[name] = vectors
        else:
            print(f"    -> bỏ qua người này (cần >= {MIN_IMAGES_PER_PERSON} ảnh đạt)")
    return people


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Khoảng tin cậy chính xác cho tỉ lệ k/n (không cần scipy: chia đôi trên hàm phân phối nhị thức,
    tính bằng log để n lớn - hàng triệu cặp khác người - không tràn số)."""
    if n == 0:
        return (math.nan, math.nan)

    def log_pmf(i: int, p: float) -> float:
        return math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)

    def cdf(k_: int, p: float) -> float:
        if k_ < 0:
            return 0.0
        if k_ >= n:
            return 1.0
        # cộng từ phía có ít số hạng hơn
        if k_ <= n // 2:
            return min(1.0, sum(math.exp(log_pmf(i, p)) for i in range(k_ + 1)))
        return max(0.0, 1.0 - sum(math.exp(log_pmf(i, p)) for i in range(k_ + 1, n + 1)))

    def bisect(pred) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if pred(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else bisect(lambda p: 1.0 - cdf(k - 1, p) >= alpha / 2)
    upper = 1.0 if k == n else bisect(lambda p: cdf(k, p) <= alpha / 2)
    return (lower, upper)


def rates_at(genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> dict:
    fa = int((impostor >= threshold).sum())
    fr = int((genuine < threshold).sum())
    return {
        "threshold": float(threshold),
        "far": fa / len(impostor) if len(impostor) else math.nan,
        "far_ci95": clopper_pearson(fa, len(impostor)),
        "false_accepts": fa,
        "impostor_pairs": int(len(impostor)),
        "frr": fr / len(genuine) if len(genuine) else math.nan,
        "frr_ci95": clopper_pearson(fr, len(genuine)),
        "false_rejects": fr,
        "genuine_pairs": int(len(genuine)),
    }


def print_rates(title: str, r: dict) -> None:
    print(
        f"{title} @ {r['threshold']:.3f}: "
        f"FAR {r['far']:.4%} [{r['far_ci95'][0]:.4%}; {r['far_ci95'][1]:.4%}] ({r['false_accepts']}/{r['impostor_pairs']}) | "
        f"FRR {r['frr']:.2%} [{r['frr_ci95'][0]:.2%}; {r['frr_ci95'][1]:.2%}] ({r['false_rejects']}/{r['genuine_pairs']})"
    )


def summarize(genuine: np.ndarray, impostor: np.ndarray) -> None:
    print(f"\nCặp cùng người: {len(genuine)} | cặp khác người: {len(impostor)}")
    print(f"  cùng người : min {genuine.min():.3f}  trung bình {genuine.mean():.3f}  max {genuine.max():.3f}")
    print(f"  khác người : min {impostor.min():.3f}  trung bình {impostor.mean():.3f}  max {impostor.max():.3f}")
    print("\n ngưỡng |   FAR    |   FRR")
    for t in (0.30, 0.363, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        print(f"  {t:.3f} | {(impostor >= t).mean():7.3%} | {(genuine < t).mean():7.2%}")


def pair_scores(people: dict[str, list[np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    # Tính theo khối ma trận: dataset vài nghìn ảnh có hàng chục triệu cặp khác người,
    # vòng lặp Python từng cặp sẽ chạy hàng chục phút
    blocks = [np.vstack(vectors) for vectors in people.values()]
    genuine, impostor = [], []
    for i, block in enumerate(blocks):
        same = block @ block.T
        genuine.append(same[np.triu_indices(len(block), 1)])
        if i + 1 < len(blocks):
            others = np.vstack(blocks[i + 1 :])
            impostor.append((block @ others.T).ravel())
    return np.concatenate(genuine), np.concatenate(impostor)


def choose_threshold(genuine: np.ndarray, impostor: np.ndarray, max_far: float) -> tuple[float, str]:
    thresholds = np.round(np.arange(0.10, 0.90, 0.005), 3)
    rows = []
    for t in thresholds:
        far = float((impostor >= t).mean())
        frr = float((genuine < t).mean())
        rows.append((float(t), far, frr))

    passing = [row for row in rows if row[1] <= max_far]
    if passing:
        best = min(passing, key=lambda row: (row[2], -row[0]))
        return best[0], f"FAR {best[1]:.4%} <= {max_far:.4%}, FRR {best[2]:.2%}"

    eer = min(rows, key=lambda row: abs(row[1] - row[2]))
    return eer[0], f"không ngưỡng nào đạt FAR <= {max_far:.4%} - lấy EER (FAR {eer[1]:.2%}, FRR {eer[2]:.2%})"


def write_env(threshold: float) -> None:
    env_path = ROOT / ".env"
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    lines = [line for line in lines if not line.startswith("FACE_MATCH_THRESHOLD=")]
    lines.append(f"FACE_MATCH_THRESHOLD={threshold}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Đã ghi FACE_MATCH_THRESHOLD={threshold} vào {env_path} - khởi động lại AI service để áp dụng")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-far", type=float, default=0.001, help="FAR tối đa chấp nhận (mặc định 0.001 = 0.1%%)")
    parser.add_argument("--write-env", action="store_true", help="Ghi ngưỡng đề xuất vào .env")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="Thư mục <nguoi>/*.jpg dùng để hiệu chỉnh")
    parser.add_argument("--max-identities", type=int, default=None, help="Chỉ lấy ngẫu nhiên N người (theo --seed)")
    parser.add_argument("--max-per-identity", type=int, default=None, help="Mỗi người lấy ngẫu nhiên tối đa M ảnh")
    parser.add_argument("--seed", type=int, default=2026, help="Seed lấy mẫu (mặc định 2026) - ghi vào bài để tái lập")
    parser.add_argument(
        "--eval-dir", default=None,
        help="Tập đánh giá riêng <nguoi>/*.jpg (người KHÁC tập hiệu chỉnh): đo FAR/FRR ở ngưỡng đã chọn",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Dùng ngưỡng cố định thay vì hiệu chỉnh (vd 0.45 đang triển khai); không ghi .env",
    )
    parser.add_argument("--out", default=None, help="Ghi toàn bộ kết quả ra file JSON")
    return parser


def load_set(directory: Path, args, label: str, sample: bool) -> dict[str, list[np.ndarray]]:
    if not directory.is_dir():
        raise SystemExit(f"Chưa có {directory} - thu ảnh trước bằng scripts/collect_faces.py")
    selected = select_files(
        directory,
        args.max_identities if sample else None,
        args.max_per_identity if sample else None,
        args.seed,
    )
    print(f"Đọc tập {label}: {directory} ({len(selected)} người, {sum(map(len, selected.values()))} ảnh)")
    people = load_embeddings(selected)
    if len(people) < MIN_PEOPLE:
        raise SystemExit(f"Tập {label}: cần ít nhất {MIN_PEOPLE} người (mỗi người >= {MIN_IMAGES_PER_PERSON} ảnh đạt)")
    return people


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    result: dict = {"args": {k: v for k, v in vars(args).items()}}

    calib = load_set(Path(args.dataset_dir), args, "hiệu chỉnh", sample=True)
    genuine, impostor = pair_scores(calib)
    summarize(genuine, impostor)
    result["calibration"] = {"identities": len(calib), "images": sum(map(len, calib.values()))}

    if args.threshold is not None:
        threshold, note = args.threshold, "ngưỡng cố định (--threshold)"
    else:
        threshold, note = choose_threshold(genuine, impostor, args.max_far)
    print(f"\nNgưỡng: {threshold} ({note})")
    result["threshold"] = threshold
    result["threshold_note"] = note
    result["calibration"]["rates"] = rates_at(genuine, impostor, threshold)
    print_rates("Tập hiệu chỉnh", result["calibration"]["rates"])
    if impostor.max() >= threshold:
        print("  Lưu ý: vẫn có cặp khác người vượt ngưỡng - thu thêm ảnh/người để ước lượng chắc hơn")

    if args.eval_dir:
        evaluation = load_set(Path(args.eval_dir), args, "đánh giá", sample=False)
        overlap = sorted(set(evaluation) & set(calib))
        if overlap:
            raise SystemExit(f"Tập đánh giá trùng người với tập hiệu chỉnh: {overlap[:5]} - phải tách người")
        g_eval, i_eval = pair_scores(evaluation)
        result["evaluation"] = {
            "identities": len(evaluation),
            "images": sum(map(len, evaluation.values())),
            "rates": rates_at(g_eval, i_eval, threshold),
        }
        print()
        print_rates("Tập đánh giá", result["evaluation"]["rates"])
        print(f"  ({len(evaluation)} người - CI theo cặp lạc quan hơn thực tế, xem docstring)")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Đã ghi {out}")

    if args.write_env and args.threshold is None:
        write_env(threshold)
    return result


if __name__ == "__main__":
    main()
