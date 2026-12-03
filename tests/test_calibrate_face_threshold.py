"""Script hiệu chỉnh ngưỡng khuôn mặt: lấy mẫu có seed, tách tập đánh giá, khoảng tin cậy (E-B)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import calibrate_face_threshold as cal


def make_dataset(root, people: int, per_person: int, prefix: str = "id"):
    for p in range(people):
        d = root / f"{prefix}{p:03d}"
        d.mkdir(parents=True)
        for i in range(per_person):
            # nội dung file = "<người>:<ảnh>" để dịch vụ giả sinh vector theo người
            (d / f"{i:02d}.jpg").write_bytes(f"{prefix}{p}:{i}".encode())
    return root


class FakeService:
    """Mỗi người một hướng ngẫu nhiên cố định + nhiễu nhỏ -> cùng người cosine cao, khác người thấp."""

    def analyze(self, data: bytes):
        person, image = data.decode().split(":")
        base = np.random.default_rng(abs(hash(person)) % 2**32).normal(size=64)
        noise = np.random.default_rng(abs(hash(data)) % 2**32).normal(size=64) * 0.25
        v = base / np.linalg.norm(base) + noise / np.linalg.norm(base)
        v = v / np.linalg.norm(v)
        return SimpleNamespace(ok=True, embedding=v.tolist())


@pytest.fixture(autouse=True)
def fake_service(monkeypatch):
    monkeypatch.setattr(cal, "build_service", lambda: FakeService())


def test_select_files_lay_mau_theo_seed_va_tai_lap_duoc(tmp_path):
    make_dataset(tmp_path, people=20, per_person=8)
    a = cal.select_files(tmp_path, max_identities=5, max_per_identity=3, seed=7)
    b = cal.select_files(tmp_path, max_identities=5, max_per_identity=3, seed=7)
    c = cal.select_files(tmp_path, max_identities=5, max_per_identity=3, seed=8)
    assert a == b
    assert a != c
    assert len(a) == 5 and all(len(files) == 3 for files in a.values())


def test_select_files_khong_gioi_han_thi_lay_het(tmp_path):
    make_dataset(tmp_path, people=3, per_person=6)
    sel = cal.select_files(tmp_path)
    assert len(sel) == 3 and all(len(f) == 6 for f in sel.values())


@pytest.mark.parametrize(
    "k,n,lo,hi",
    [
        (8, 8, 0.6306, 1.0),  # đúng như số trong bài (8/8)
        (8, 9, 0.5175, 0.9972),  # 8/9
        (0, 4950, 0.0, 0.000745),  # 0 nhận nhầm trên 4950 cặp khác người
    ],
)
def test_clopper_pearson(k, n, lo, hi):
    got = cal.clopper_pearson(k, n)
    assert got[0] == pytest.approx(lo, abs=2e-4)
    assert got[1] == pytest.approx(hi, abs=2e-4)


def test_clopper_pearson_n_lon_khong_tran_so():
    lo, hi = cal.clopper_pearson(3, 2_000_000)
    assert 0 < lo < 1.5e-6 < hi < 5e-6


def test_rates_at():
    genuine = np.array([0.9, 0.8, 0.4, 0.7])
    impostor = np.array([0.1, 0.5, 0.2, 0.3, 0.0])
    r = cal.rates_at(genuine, impostor, 0.45)
    assert (r["false_rejects"], r["genuine_pairs"]) == (1, 4)
    assert (r["false_accepts"], r["impostor_pairs"]) == (1, 5)
    assert r["frr"] == pytest.approx(0.25) and r["far"] == pytest.approx(0.2)


def test_main_hieu_chinh_roi_danh_gia_tren_tap_rieng(tmp_path):
    calib = make_dataset(tmp_path / "calib", people=12, per_person=6, prefix="dg")
    evald = make_dataset(tmp_path / "eval", people=4, per_person=6, prefix="vol")
    out = tmp_path / "res" / "eb1.json"
    result = cal.main([
        "--dataset-dir", str(calib), "--max-identities", "8", "--max-per-identity", "5",
        "--seed", "1", "--eval-dir", str(evald), "--out", str(out),
    ])
    assert result["calibration"]["identities"] == 8
    assert result["calibration"]["images"] == 40
    assert result["evaluation"]["identities"] == 4
    # tập đánh giá KHÔNG bị lấy mẫu: đủ 4 người x 6 ảnh -> 4*15 cặp cùng người
    assert result["evaluation"]["rates"]["genuine_pairs"] == 60
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["threshold"] == result["threshold"]


def test_main_nguong_co_dinh_khong_hieu_chinh(tmp_path):
    d = make_dataset(tmp_path / "d", people=3, per_person=5)
    result = cal.main(["--dataset-dir", str(d), "--threshold", "0.45"])
    assert result["threshold"] == 0.45
    assert result["calibration"]["rates"]["threshold"] == 0.45


def test_main_tu_choi_tap_danh_gia_trung_nguoi(tmp_path):
    calib = make_dataset(tmp_path / "calib", people=3, per_person=5, prefix="p")
    evald = make_dataset(tmp_path / "eval", people=3, per_person=5, prefix="p")
    with pytest.raises(SystemExit, match="trùng người"):
        cal.main(["--dataset-dir", str(calib), "--eval-dir", str(evald)])
