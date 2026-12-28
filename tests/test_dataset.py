import h5py
import numpy as np
import pytest

from experiments import dataset

SIZES = [(400, 500), (100, 90), (340, 333)]  # height, width


@pytest.fixture
def path(tmp_path):
    """A file laid out like gtsegs_ijcv.mat: MATLAB cell arrays of references, axes reversed."""
    path = tmp_path / "gtsegs_ijcv.mat"
    with h5py.File(path, "w") as file:

        def cells(name, arrays):
            references = [
                file.create_dataset(f"refs/{name}{i}", data=array).ref
                for i, array in enumerate(arrays)
            ]
            column = np.array(references, dtype=h5py.ref_dtype)[:, None]
            return file.create_dataset(name, data=column, dtype=h5py.ref_dtype)

        def text(values):
            return [np.array([[ord(c)] for c in value], dtype=np.uint16) for value in values]

        images, masks = [], []
        for height, width in SIZES:
            image = np.zeros((height, width, 3), np.uint8)
            image[0, -1] = (10, 20, 30)
            mask = np.zeros((height // 2, width // 2), np.uint8)
            mask[0, -1] = 1
            images.append(image.transpose(2, 1, 0))
            inner = file.create_dataset(f"refs/mask{height}", data=mask.T).ref
            masks.append(np.array([[inner]], dtype=h5py.ref_dtype))
        cells("value/img", images)
        cells("value/gt", masks)
        cells("value/id", text(["n01_1", "n02_2", "n03_3"]))
        cells("value/target", text(["n01", "n02", "n03"]))
    return path


def test_records(path):
    found = dataset.records(path)
    assert [(r.index, r.image_id, r.synset) for r in found] == [
        (0, "n01_1", "n01"),
        (1, "n02_2", "n02"),
        (2, "n03_3", "n03"),
    ]
    assert [(r.height, r.width) for r in found] == SIZES


def test_records_drops_duplicates(path, monkeypatch):
    monkeypatch.setattr(dataset, "DUPLICATES", frozenset({1}))
    assert [r.index for r in dataset.records(path)] == [0, 2]


def test_read_keeps_orientation(path):
    with h5py.File(path, "r") as file:
        image, mask = dataset.read(file, 0)
    assert image.size == (500, 400)
    assert image.getpixel((499, 0)) == (10, 20, 30)
    assert mask.size == (250, 200)
    assert mask.getpixel((249, 0)) == 255
    assert np.asarray(mask).sum() == 255


def test_pool_excludes_small_and_pilot_images(path, monkeypatch):
    monkeypatch.setattr(dataset, "PILOT_SIZE", 1)
    pool = dataset.image_pool(path)
    assert len(pool) == 1
    assert pool[0].index in (0, 2)


def test_dataset_path(path, monkeypatch):
    monkeypatch.setenv("VIT_DATA", str(path.parent))
    assert dataset.dataset_path() == path
    monkeypatch.setenv("VIT_DATA", str(path.parent / "missing"))
    with pytest.raises(FileNotFoundError):
        dataset.dataset_path()
    monkeypatch.delenv("VIT_DATA")
    with pytest.raises(RuntimeError, match="VIT_DATA"):
        dataset.dataset_path()
