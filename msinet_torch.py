"""PyTorch port of the MSI-Net inference graph.

The reference implementation lives in ``model.py`` (TensorFlow 1.13) and the
numbers reproduced here are those of the frozen ``model_<dataset>_cpu.pb``
graphs published by the authors.  Every parameter name matches the TF node path
with the ``/`` replaced by ``_`` (``conv1/conv1_2/kernel`` -> ``conv1_2.weight``),
so ``tools/convert_weights.py`` can map a GraphDef onto this module one to one.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# In channel order R, G, B: the frozen graph subtracts this itself, on the raw
# 0..255 RGB input, so forward() expects exactly that and not a normalised image.
IMAGENET_MEAN = (103.939, 116.779, 123.68)


def _conv(cin: int, cout: int, kernel_size: int = 3, dilation: int = 1) -> nn.Conv2d:
    """A conv whose padding reproduces TF's ``padding="same"``.

    Scope: odd kernels with stride 1, the only combination this graph uses. TF
    then pads symmetrically by ``kernel_size // 2`` per side, and for a dilated
    conv by the same amount counted on the *effective* kernel -- i.e. the pad
    equals the dilation rate (2 for conv5, 4/8/12 for the atrous ASPP branches).
    """
    padding = dilation * (kernel_size // 2)
    return nn.Conv2d(cin, cout, kernel_size, padding=padding, dilation=dilation)


class MSINet(nn.Module):
    """VGG16 encoder with dilated tail + ASPP + 3-step bilinear decoder."""

    def __init__(self) -> None:
        super().__init__()

        # Encoder: VGG16's 13 convs, the last three dilated by 2 (model.py
        # _encoder drops the downsampling they would otherwise have).
        self.conv1_1 = _conv(3, 64)
        self.conv1_2 = _conv(64, 64)
        self.conv2_1 = _conv(64, 128)
        self.conv2_2 = _conv(128, 128)
        self.conv3_1 = _conv(128, 256)
        self.conv3_2 = _conv(256, 256)
        self.conv3_3 = _conv(256, 256)
        self.conv4_1 = _conv(256, 512)
        self.conv4_2 = _conv(512, 512)
        self.conv4_3 = _conv(512, 512)
        self.conv5_1 = _conv(512, 512, dilation=2)
        self.conv5_2 = _conv(512, 512, dilation=2)
        self.conv5_3 = _conv(512, 512, dilation=2)

        # ASPP: 1x1 + three dilated 3x3 + a global-average branch, then a 1x1 fuse.
        features = 256 + 512 + 512  # layer10, layer14 and layer18 concatenated
        self.aspp_conv1_1 = _conv(features, 256, 1)
        self.aspp_conv1_2 = _conv(features, 256, dilation=4)
        self.aspp_conv1_3 = _conv(features, 256, dilation=8)
        self.aspp_conv1_4 = _conv(features, 256, dilation=12)
        self.aspp_conv1_5 = _conv(features, 256, 1)  # applied to the 1x1 average
        self.aspp_conv2 = _conv(5 * 256, 256, 1)

        # Decoder: three (upsample x2 -> 3x3 conv -> ReLU) blocks, then a 3x3
        # conv down to the single saliency channel, without activation.
        self.decoder_conv1 = _conv(256, 128)
        self.decoder_conv2 = _conv(128, 64)
        self.decoder_conv3 = _conv(64, 32)
        self.decoder_conv4 = _conv(32, 1)

    @staticmethod
    def _maxpool_same(x: torch.Tensor) -> torch.Tensor:
        """TF ``max_pooling2d(k=2, s=1, padding="same")``.

        SAME with stride 1 on an even kernel pads one extra row and column *at the
        end* (bottom/right), never symmetrically.  TF pads with -inf; the dtype's
        minimum is the same thing for a max and keeps the tensor free of infinities.

        The constant is written out instead of read from ``torch.finfo(x.dtype)``:
        that expression is a Python-level attribute access on the traced tensor's
        dtype, which ``torch.fx``'s symbolic tracer refuses, so the whole graph
        could not be traced.  It is float32's minimum, the dtype this model runs
        in.
        """
        x = F.pad(x, (0, 1, 0, 1), value=-3.4028234663852886e38)
        return F.max_pool2d(x, kernel_size=2, stride=1)

    def _upsample(self, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """TF1 ``ResizeBilinear(align_corners=False, half_pixel_centers=False)``.

        The legacy TF1 kernel samples at ``i * in/out`` (i.e. ``[0, in)``) instead
        of at half-pixel centres, so neither ``align_corners`` setting of
        ``F.interpolate`` matches it: on this graph they differ by ~50 gray levels.
        Hence the manual lerp.
        """
        in_h, in_w = x.shape[-2:]
        out_h, out_w = size
        ys = torch.arange(out_h, dtype=x.dtype, device=x.device) * (in_h / out_h)
        xs = torch.arange(out_w, dtype=x.dtype, device=x.device) * (in_w / out_w)
        y0 = ys.floor().long().clamp_(0, in_h - 1)
        x0 = xs.floor().long().clamp_(0, in_w - 1)
        y1 = (y0 + 1).clamp_(max=in_h - 1)
        x1 = (x0 + 1).clamp_(max=in_w - 1)
        wy = (ys - y0.to(ys.dtype)).view(1, 1, out_h, 1)
        wx = (xs - x0.to(xs.dtype)).view(1, 1, 1, out_w)

        top = torch.lerp(x.index_select(2, y0).index_select(3, x0),
                         x.index_select(2, y0).index_select(3, x1), wx)
        bottom = torch.lerp(x.index_select(2, y1).index_select(3, x0),
                            x.index_select(2, y1).index_select(3, x1), wx)
        return torch.lerp(top, bottom, wy)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Args: (N,3,H,W) float32, RGB, pixel values in 0..255.

        Returns: (N,1,H',W') in [0,1], min-max normalised per image; H' and W' are
        the encoder's downsampled grid scaled back up by 8, which equals the input
        size only when the input dimensions are multiples of 8.
        """
        mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        x = images - mean

        l01 = F.relu(self.conv1_1(x))
        l02 = F.relu(self.conv1_2(l01))
        l03 = F.max_pool2d(l02, 2, 2)  # VALID k2s2
        l04 = F.relu(self.conv2_1(l03))
        l05 = F.relu(self.conv2_2(l04))
        l06 = F.max_pool2d(l05, 2, 2)
        l07 = F.relu(self.conv3_1(l06))
        l08 = F.relu(self.conv3_2(l07))
        l09 = F.relu(self.conv3_3(l08))
        l10 = F.max_pool2d(l09, 2, 2)
        l11 = F.relu(self.conv4_1(l10))
        l12 = F.relu(self.conv4_2(l11))
        l13 = F.relu(self.conv4_3(l12))
        l14 = self._maxpool_same(l13)
        l15 = F.relu(self.conv5_1(l14))
        l16 = F.relu(self.conv5_2(l15))
        l17 = F.relu(self.conv5_3(l16))
        l18 = self._maxpool_same(l17)

        features = torch.cat((l10, l14, l18), dim=1)
        size = (int(features.shape[-2]), int(features.shape[-1]))

        branch1 = F.relu(self.aspp_conv1_1(features))
        branch2 = F.relu(self.aspp_conv1_2(features))
        branch3 = F.relu(self.aspp_conv1_3(features))
        branch4 = F.relu(self.aspp_conv1_4(features))

        # Global scene context: average to 1x1, project, then spread back over the
        # feature grid.  Resampling 1x1 samples at i/out, which lies in [0, 1), so it
        # floors to pixel 0 and the next neighbour clamps back to 0: a constant fill
        # in TF too, not an interpolation.
        branch5 = features.mean(dim=(2, 3), keepdim=True)
        branch5 = F.relu(self.aspp_conv1_5(branch5))
        branch5 = self._upsample(branch5, size)

        context = torch.cat((branch1, branch2, branch3, branch4, branch5), dim=1)
        aspp = F.relu(self.aspp_conv2(context))

        dec = self._upsample(aspp, (size[0] * 2, size[1] * 2))
        dec = F.relu(self.decoder_conv1(dec))
        dec = self._upsample(dec, (size[0] * 4, size[1] * 4))
        dec = F.relu(self.decoder_conv2(dec))
        dec = self._upsample(dec, (size[0] * 8, size[1] * 8))
        dec = F.relu(self.decoder_conv3(dec))
        maps = self.decoder_conv4(dec)

        low = maps.amin(dim=(1, 2, 3), keepdim=True)
        maps = maps - low
        high = maps.amax(dim=(1, 2, 3), keepdim=True)
        return maps / (1e-7 + high)
