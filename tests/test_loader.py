import numpy as np
import pytest

from xraytarteeb.io import ImageLoadError, load_image

from .conftest import RAW_PATIENT_ID, chest_like, dicom_bytes, png_bytes


def test_png_8bit_scaled_to_unit():
    img = chest_like()
    out = load_image(png_bytes(img), "x.png")
    assert out.pixels.dtype == np.float32
    assert out.pixels.shape == img.shape
    assert np.allclose(out.pixels, img, atol=1 / 255 + 1e-6)
    assert not out.meta.is_dicom


def test_png_16bit():
    out = load_image(png_bytes(chest_like(), bits=16), "x.png")
    assert 0 <= out.pixels.min() and out.pixels.max() <= 1


def test_dicom_monochrome1_is_inverted():
    img = chest_like()
    m2 = load_image(dicom_bytes(img, "MONOCHROME2")).pixels
    m1 = load_image(dicom_bytes(img, "MONOCHROME1")).pixels
    # both should display the same way (bone bright)
    assert np.corrcoef(m1.ravel(), m2.ravel())[0, 1] > 0.99


def test_dicom_metadata_and_age():
    out = load_image(dicom_bytes(chest_like(), age="010Y", view="AP"))
    m = out.meta
    assert m.is_dicom and m.modality == "DX" and m.view_position == "AP"
    assert m.patient_age_years == pytest.approx(10)
    assert m.accession == "ACC123"
    assert m.patient_id == RAW_PATIENT_ID
    assert RAW_PATIENT_ID not in repr(m)


def test_corrupt_file_raises():
    with pytest.raises(ImageLoadError):
        load_image(b"not an image at all", "x.png")


def test_empty_file_raises():
    with pytest.raises(ImageLoadError):
        load_image(b"", "x.dcm")
