import numpy as np
import torch

from predict import pad_image, resize_image


def _synthetic_map(height: int, width: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    return (np.sin(yy / 17.0) + np.cos(xx / 23.0)) * 40.0 + 128.0


def test_pad_image_2d_and_3d_geometry_matches() -> None:
    height, width = 10, 14
    image_2d = np.ones((height, width), dtype=np.float32)
    image_3d = np.repeat(image_2d[:, :, None], 3, axis=2)
    padded_2d = pad_image(image_2d, (20, 24), 0.0)
    padded_3d = pad_image(image_3d, (20, 24), 126.0)
    assert padded_2d.shape == (20, 24)
    assert padded_3d.shape == (20, 24, 3)
    # odd offsets: floor before, ceil after -> 5 rows/5 cols before
    assert (padded_2d[5:15, 5:19] == 1.0).all()
    assert (padded_3d[5:15, 5:19, :] == 1.0).all()
    mask = np.ones((20, 24), dtype=bool)
    mask[5:15, 5:19] = False
    assert (padded_2d[mask] == 0.0).all()
    assert (padded_3d[mask] == 126.0).all()


def test_map_transform_parity_with_image_transform() -> None:
    height, width = 1200, 1920
    target = (240, 320)
    # 1920x1200 -> ratio min(240/1200, 320/1920) = 1/6 -> 200x320, pad 20/20.
    pattern = _synthetic_map(height, width)
    image = np.repeat(pattern[:, :, None], 3, axis=2)
    image_t = pad_image(resize_image(image, target), target, 126.0)
    map_t = pad_image(resize_image(pattern, target), target, 0.0)
    assert image_t.shape == (240, 320, 3)
    assert map_t.shape == (240, 320)
    assert (map_t[:20, :] == 0.0).all()
    assert (map_t[220:, :] == 0.0).all()
    assert np.allclose(image_t[:20, :, 0], 126.0)
    assert np.allclose(image_t[220:, :, 0], 126.0)
    assert map_t[20:220].std() > 0
    assert np.allclose(image_t[20:220, :, 0], map_t[20:220], atol=1e-4)


def test_resize_image_2d_matches_channel_of_3d() -> None:
    rng = np.random.default_rng(7)
    image = rng.random((360, 480, 3)).astype(np.float32) * 255.0
    for target in [(240, 320), (360, 360)]:
        by_channel = [resize_image(image[:, :, c], target) for c in range(3)]
        stacked = resize_image(image, target)
        assert stacked.shape == (*by_channel[0].shape, 3)
        for c in range(3):
            assert np.allclose(stacked[:, :, c], by_channel[c], atol=1e-4)


def test_gradients_flow_through_minmax_normalisation() -> None:
    from msinet_torch import MSINet

    torch.manual_seed(0)
    model = MSINet()
    model.train()
    images = torch.rand(1, 3, 32, 32) * 255.0
    out = model(images)
    # forward ends with per-image min-max normalisation into [0, 1]
    assert abs(float(out.detach().min())) < 1e-6
    assert abs(float(out.detach().max()) - 1.0) < 1e-4
    target = torch.zeros_like(out)
    target[0, 0, 8:24, 8:24] = 1.0
    loss = torch.nn.functional.mse_loss(out, target)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"no gradient on {name}"
        assert float(param.grad.abs().sum()) > 0.0, f"zero gradient on {name}"
