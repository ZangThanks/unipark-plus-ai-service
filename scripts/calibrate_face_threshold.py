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
"""

import argparse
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


def load_embeddings(dataset_dir: Path) -> dict[str, list[np.ndarray]]:
    service = build_service()
    people: dict[str, list[np.ndarray]] = {}
    for person_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        vectors = []
        skipped = 0
        for image_path in sorted(person_dir.glob("*.jpg")) + sorted(person_dir.glob("*.png")):
            result = service.analyze(image_path.read_bytes())
            if result.ok and result.embedding:
                vectors.append(np.asarray(result.embedding, dtype=np.float32))
            else:
                skipped += 1
        print(f"  {person_dir.name}: {len(vectors)} ảnh dùng được, bỏ {skipped}")
        if len(vectors) >= MIN_IMAGES_PER_PERSON:
            people[person_dir.name] = vectors
        else:
            print(f"    -> bỏ qua người này (cần >= {MIN_IMAGES_PER_PERSON} ảnh đạt)")
    return people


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-far", type=float, default=0.001, help="FAR tối đa chấp nhận (mặc định 0.001 = 0.1%%)")
    parser.add_argument("--write-env", action="store_true", help="Ghi ngưỡng đề xuất vào .env")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="Thư mục <nguoi>/*.jpg")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_dir():
        raise SystemExit(f"Chưa có {dataset_dir} - thu ảnh trước bằng scripts/collect_faces.py")

    print(f"Đọc ảnh trong {dataset_dir}")
    people = load_embeddings(dataset_dir)
    if len(people) < MIN_PEOPLE:
        raise SystemExit(f"Cần ít nhất {MIN_PEOPLE} người (mỗi người >= {MIN_IMAGES_PER_PERSON} ảnh đạt)")

    genuine, impostor = pair_scores(people)
    print(f"\nCặp cùng người: {len(genuine)} | cặp khác người: {len(impostor)}")
    print(f"  cùng người : min {genuine.min():.3f}  trung bình {genuine.mean():.3f}  max {genuine.max():.3f}")
    print(f"  khác người : min {impostor.min():.3f}  trung bình {impostor.mean():.3f}  max {impostor.max():.3f}")

    print("\n ngưỡng |   FAR    |   FRR")
    for t in (0.30, 0.363, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        print(f"  {t:.3f} | {(impostor >= t).mean():7.3%} | {(genuine < t).mean():7.2%}")

    threshold, note = choose_threshold(genuine, impostor, args.max_far)
    print(f"\nNgưỡng đề xuất: {threshold} ({note})")
    if impostor.max() >= threshold:
        print("  Lưu ý: vẫn có cặp khác người vượt ngưỡng - thu thêm ảnh/người để ước lượng chắc hơn")

    if args.write_env:
        write_env(threshold)


if __name__ == "__main__":
    main()
