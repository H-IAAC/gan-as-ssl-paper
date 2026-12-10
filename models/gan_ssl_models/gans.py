import lightning as L
import torch
import torch.optim as optim
import numpy as np
from torch import Tensor
import torch.nn.functional as F
import torch.nn as nn
from minerva.models.nets.tfc import IgnoreWhenBatch1
from copy import deepcopy
from typing import Union, Optional


class TTSGAN_Generator(nn.Module):
    def __init__(
        self,
        seq_len: int = 150,
        patch_size: int = 15,
        channels: int = 3,
        latent_dim: int = 100,
        embed_dim: int = 10,
        depth: int = 3,
        num_heads: int = 5,
        forward_drop_rate: float = 0.5,
        attn_drop_rate: float = 0.5,
        squeeze_output: bool = True,
    ):
        """The TTSGAN generator is designed to generate time series data using a
        transformer-based architecture. It takes a latent vector as input and outputs
        a time series data.

        Parameters
        ----------
        seq_len : int, optional
            size of the time sequence, by default 150
        patch_size : int, optional
            size of the transformer patch size, by default 15
        channels : int, optional
            number of axis or channels, by default 3
        latent_dim : int, optional
            latent dimention, by default 100
        embed_dim : int, optional
            embeded dimention, by default 10
        depth : int, optional
            times the network will be repeted (transformer), by default 3
        num_heads : int, optional
            number of transformer heads, by default 5
        forward_drop_rate : float, optional
            forward dropout rate, by default 0.5
        attn_drop_rate : float, optional
            attention drop rate, by default 0.5
        squeeze_output: bool, optional
            whether to squeeze the output of the generator
            (e.g chosing between (b, c, 1, seq_len) by setting False
            or (b, c, seq_len) by setting True), by default True
        """
        super(TTSGAN_Generator, self).__init__()
        self.channels = channels
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.depth = depth
        self.num_heads = num_heads
        self.attn_drop_rate = attn_drop_rate
        self.forward_drop_rate = forward_drop_rate
        self.squeeze_output = squeeze_output

        self.l1 = nn.Linear(self.latent_dim, self.seq_len * self.embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, self.embed_dim))
        self.blocks = Gen_TransformerEncoder(
            depth=self.depth,
            num_heads=self.num_heads,
            emb_size=self.embed_dim,
            drop_p=self.attn_drop_rate,
            forward_drop_p=self.forward_drop_rate,
        )

        self.deconv = nn.Sequential(nn.Conv2d(self.embed_dim, self.channels, 1, 1, 0))

    def forward(self, z):
        x = self.l1(z).view(-1, self.seq_len, self.embed_dim)
        x = x + self.pos_embed
        H, W = 1, self.seq_len
        x = self.blocks(x)
        x = x.reshape(x.shape[0], 1, x.shape[1], x.shape[2])
        output = self.deconv(x.permute(0, 3, 1, 2))
        output = output.view(-1, self.channels, H, W)
        if self.squeeze_output:
            output = output.squeeze(dim=2)
        return output


class Gen_TransformerEncoderBlock(nn.Sequential):
    def __init__(
        self, emb_size, num_heads=5, drop_p=0.5, forward_expansion=4, forward_drop_p=0.5
    ):
        super().__init__(
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    MultiHeadAttention(emb_size, num_heads, drop_p),
                    nn.Dropout(drop_p),
                )
            ),
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    FeedForwardBlock(
                        emb_size, expansion=forward_expansion, drop_p=forward_drop_p
                    ),
                    nn.Dropout(drop_p),
                )
            ),
        )


class Gen_TransformerEncoder(nn.Sequential):
    def __init__(self, depth=8, **kwargs):
        super().__init__(*[Gen_TransformerEncoderBlock(**kwargs) for _ in range(depth)])


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        """
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        """
        queries = self.rearrange_tensor(self.queries(x), num_heads=self.num_heads)
        keys = self.rearrange_tensor(self.keys(x), num_heads=self.num_heads)
        values = self.rearrange_tensor(self.values(x), num_heads=self.num_heads)

        energy = torch.einsum(
            "bhqd, bhkd -> bhqk", queries, keys
        )  # batch, num_heads, query_len, key_len
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)

        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum("bhal, bhlv -> bhav ", att, values)
        # print(f'out shape: {out.shape}')
        # out = rearrange(out, "b h n d -> b n (h d)")
        b, h, n, d = out.shape
        out = out.permute(0, 2, 1, 3).reshape(b, n, h * d)
        # print(f'out final shape: {out.shape}')
        out = self.projection(out)
        return out

    def rearrange_tensor(self, x: Tensor, num_heads: int) -> Tensor:
        """
        Rearrange tensor from shape (b, n, h * d) to (b, h, n, d).

        Args:
            x (Tensor): Input tensor with shape (b, n, h * d).
            num_heads (int): Number of heads (h).

        Returns:
            Tensor: Rearranged tensor with shape (b, h, n, d).
        """
        b, n, hd = x.shape
        d = (
            hd // num_heads
        )  # Calcula a dimensão `d` dividindo pela quantidade de cabeças

        # Redimensiona para (b, n, h, d) e reorganiza para (b, h, n, d)
        return x.view(b, n, num_heads, d).permute(0, 2, 1, 3)


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class Dis_TransformerEncoderBlock(nn.Sequential):
    def __init__(
        self,
        emb_size=100,
        num_heads=5,
        drop_p=0.0,
        forward_expansion=4,
        forward_drop_p=0.0,
    ):
        super().__init__(
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    MultiHeadAttention(emb_size, num_heads, drop_p),
                    nn.Dropout(drop_p),
                )
            ),
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    FeedForwardBlock(
                        emb_size, expansion=forward_expansion, drop_p=forward_drop_p
                    ),
                    nn.Dropout(drop_p),
                )
            ),
        )


class Dis_TransformerEncoder(nn.Sequential):
    def __init__(self, depth=8, **kwargs):
        super().__init__(*[Dis_TransformerEncoderBlock(**kwargs) for _ in range(depth)])


class ClassificationHead(nn.Sequential):
    def __init__(self, emb_size=100, n_classes=2):
        super().__init__()
        """
        self.clshead = nn.Sequential(
            Reduce('b n e -> b e', reduction='mean'),
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, n_classes)
        )
        """
        self.clshead = nn.Sequential(
            ReduceLayer(reduction="mean"),
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, n_classes),
        )

    def forward(self, x):
        out = self.clshead(x)
        return out


class ReduceLayer(nn.Module):
    def __init__(self, reduction: str = "mean"):
        super(ReduceLayer, self).__init__()
        self.reduction = reduction

    def forward(self, x: Tensor) -> Tensor:
        if self.reduction == "mean":
            return x.mean(dim=1)  # Reduz ao longo da dimensão `n`, resultando em (b, e)
        elif self.reduction == "sum":
            return x.sum(dim=1)
        else:
            raise ValueError(f"Unsupported reduction type: {self.reduction}")


class PatchEmbedding_Linear(nn.Module):
    # what are the proper parameters set here?
    def __init__(
        self, in_channels=21, patch_size=16, emb_size=100, seq_len=1024, unsqueeze=True
    ):
        # self.patch_size = patch_size
        super().__init__()
        self.unsqueeze = unsqueeze
        # change the conv2d parameters here
        """
        self.projection = nn.Sequential(
            Rearrange('b c (h s1) (w s2) -> b (h w) (s1 s2 c)',s1 = 1, s2 = patch_size),
            nn.Linear(patch_size*in_channels, emb_size))
        """
        self.projection = nn.Sequential(
            RearrangeLayer(
                patch_size=patch_size, s1=1
            ),  # Substitui o Rearrange do einops
            nn.Linear(patch_size * in_channels, emb_size),
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, emb_size))
        self.positions = nn.Parameter(
            torch.randn((seq_len // patch_size) + 1, emb_size)
        )

    def forward(self, x: Tensor) -> Tensor:  #
        if self.unsqueeze:
            x = x.unsqueeze(
                dim=2
            )  # as daghar uses a (b, c, seq_len) shape, we need a unsqueeze to have the original (b, c, 1, seq_len) shape
        b = x.shape[0]
        x = self.projection(x)

        # cls_tokens = repeat(self.cls_token, '() n e -> b n e', b=b)
        cls_tokens = self.cls_token.repeat(
            b, 1, 1
        )  # Personal repeat from pytorch to transfer from einops

        # prepend the cls token to the input
        x = torch.cat([cls_tokens, x], dim=1)
        # position
        x += self.positions
        return x

    # For use in change of Rearrange einops layer


class RearrangeLayer(nn.Module):
    def __init__(self, patch_size: int, s1: int = 1):
        super(RearrangeLayer, self).__init__()
        self.patch_size = patch_size
        self.s1 = s1

    def forward(self, x: Tensor) -> Tensor:
        b, c, h_s1, w_s2 = x.shape
        h, s1 = h_s1, self.s1
        w, s2 = w_s2 // self.patch_size, self.patch_size

        # Rearrange tensor
        x = x.view(b, c, h, s1, w, s2)  # shape: (b, c, h, s1, w, s2)
        x = x.permute(0, 2, 4, 3, 5, 1)  # shape: (b, h, w, s1, s2, c)
        x = x.reshape(b, h * w, s1 * s2 * c)  # shape: (b, h * w, s1 * s2 * c)

        return x


class TTSGAN_Discriminator(nn.Module):
    def __init__(
        self,
        channels=3,
        patch_size=15,
        emb_size=50,
        seq_len=150,
        depth=3,
        n_classes=1,
        unsqueeze=True,
        **kwargs,
    ):
        """The TTSGAN discriminator is designed to differentiate synthetic time series
        data from real data using a transformer-based architecture. It takes a time
        series as an input and outputs a class label.

        Parameters
        ----------
        channels : int, optional
            number of axis or channels, by default 3
        patch_size : int, optional
            size of the transformer patch size, by default 15
        emb_size : int, optional
            embedding size, by default 50
        seq_len : int, optional
            size of the time sequence, by default 150
        depth : int, optional
            times the network will be repeated (transformer), by default 3
        n_classes : int, optional
            number of classes that will be discriminated, by default 1
        unsqueeze: bool, optional
            whether to unsqueeze the input of the discriminator
            (e.g chosing between (b, c, 1, seq_len) by setting True
            or (b, c, seq_len) by setting False), by default True
        """
        super().__init__()
        # Define the backbone (feature extraction part)
        self.backbone = nn.Sequential(
            PatchEmbedding_Linear(channels, patch_size, emb_size, seq_len, unsqueeze),
            Dis_TransformerEncoder(
                depth, emb_size=emb_size, drop_p=0.5, forward_drop_p=0.5, **kwargs
            ),
        )

        # Define the classification head separately
        self.classification_head = ClassificationHead(emb_size, n_classes)

    def forward(self, x):
        """Forward pass through the discriminator."""
        # Pass through the backbone
        features = self.backbone(x)

        # Pass through the classification head
        output = self.classification_head(features)

        return output


class TTSGAN_Encoder(nn.Sequential):
    def __init__(
        self,
        channels=3,
        patch_size=15,
        emb_size=50,
        seq_len=150,
        depth=3,
        unsqueeze=True,
        **kwargs,
    ):
        """The TTSGAN encoder is designed to encode time series data using a
        transformer-based architecture.

        Parameters
        ----------
        channels : int, optional
            number of axis or channels, by default 3
        patch_size : int, optional
            size of the transformer patch size, by default 15
        emb_size : int, optional
            _embedding size, by default 50
        seq_len : int, optional
            size of the time sequence, by default 150
        depth : int, optional
            times the network will be repeted (transformer), by default 3
        unsqueeze: bool, optional
            whether to unsqueeze the input of the discriminator
            (e.g chosing between (b, c, 1, seq_len) by setting True
            or (b, c, seq_len) by setting False), by default True
        """
        super().__init__(
            PatchEmbedding_Linear(channels, patch_size, emb_size, seq_len, unsqueeze),
            Dis_TransformerEncoder(
                depth, emb_size=emb_size, drop_p=0.5, forward_drop_p=0.5, **kwargs
            ),
        )


class TCGAN_Discriminator(nn.Module):
    def __init__(
        self,
        input_shape=(60, 6),
        noise_shape=100,
        n_layers=4,
        kernel_size=10,
        strides=2,
        g_units_base=32,
        device="cpu",
        batch_1_correction: bool = False,
    ):
        """The TCGAN discriminator is designed to classify time series data using a
        convolutional neural network (CNN) architecture. It takes a time series input
        and outputs a classification score.
        Parameters
        ----------
        input_shape : tuple, optional
            Shape of the input time series data, by default (60, 6)
        noise_shape : int, optional
            Shape of the noise vector, by default 100
        n_layers : int, optional
            Number of convolutional layers, by default 4
        kernel_size : int, optional
            Size of the convolutional kernel, by default 10
        strides : int, optional
            Stride size for the convolutional layers, by default 2
        g_units_base : int, optional
            Base number of units for the generator, by default 32
        device : str, optional
            Device to run the model on, by default 'cpu'
        batch_1_correction: bool, optional
            whether to use the IgnoreWhenBatch1 wrapper for batchnorm layers
            to avoid issues when batch size is 1, by default False
        """
        super(TCGAN_Discriminator, self).__init__()
        self.input_shape = input_shape
        self.noise_shape = noise_shape
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.strides = strides
        self.g_units_base = g_units_base
        self.device = device

        self.calculate_constants()

        self.l1 = nn.Conv1d(
            self.input_shape[-1],
            self.units[0],
            self.kernel_size,
            stride=self.strides,
            padding=6,
            device=self.device,
        )
        self.l2 = nn.Conv1d(
            self.units[0],
            self.units[1],
            self.kernel_size,
            stride=self.strides,
            padding=4,
            device=self.device,
        )
        self.l3 = nn.Conv1d(
            self.units[1],
            self.units[2],
            self.kernel_size,
            stride=self.strides,
            padding=4,
            device=self.device,
        )
        self.l4 = IgnoreWhenBatch1(
            nn.BatchNorm1d(self.units[2], device=self.device), active=batch_1_correction
        )
        self.l5 = nn.Conv1d(
            self.units[2],
            self.units[3],
            self.kernel_size,
            stride=self.strides,
            padding=4,
            device=self.device,
        )
        self.l6 = IgnoreWhenBatch1(
            nn.BatchNorm1d(self.units[3], device=self.device), active=batch_1_correction
        )

        self.l7 = nn.Linear(self.layer_steps[0] * self.units[-1], 1, device=self.device)

        self.initweights()

        self.backbone = nn.Sequential(
            self.l1,
            nn.LeakyReLU(0.2),
            self.l2,
            nn.LeakyReLU(0.2),
            self.l3,
            self.l4,
            nn.LeakyReLU(0.2),
            self.l5,
            self.l6,
            nn.LeakyReLU(0.2),
            TransposeLayer(1, 2),  # Custom module for transpose like F.transpose
            nn.Flatten(start_dim=1),
        )

    def forward(self, x):
        x = self.l1(x)
        x = F.leaky_relu(x, 0.2)
        x = self.l2(x)
        x = F.leaky_relu(x, 0.2)
        x = self.l3(x)
        x = self.l4(x)
        x = F.leaky_relu(x, 0.2)
        x = self.l5(x)
        x = self.l6(x)
        x = F.leaky_relu(x, 0.2)
        x = torch.transpose(x, 1, 2)
        x = torch.flatten(x, start_dim=1)
        x = self.l7(x)
        return x

    def calculate_constants(self):
        layer_steps = [self.input_shape[0]]
        for i in range(self.n_layers):
            layer_steps.append(
                int(np.ceil(float(layer_steps[-1]) / float(self.strides)))
            )
        layer_steps.reverse()
        self.layer_steps = layer_steps

        conv_units = []
        if self.n_layers > 1:
            conv_units.append(self.g_units_base)
            for _ in range(self.n_layers - 2):  # minus the first and the last layers
                conv_units.append(conv_units[-1] * 2)
        conv_units.reverse()
        # the last layer must be aligned to the number of dimensions of input.
        conv_units.append(self.input_shape[-1])
        self.conv_units = conv_units

        units = [32]
        for _ in range(self.n_layers - 1):  # exclude the first layer.
            units.append(units[-1] * 2)
        self.units = units

    def initweights(self):
        self.l1.weight = nn.init.trunc_normal_(
            self.l1.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l1.bias.data.zero_()
        self.l2.weight = nn.init.trunc_normal_(
            self.l2.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l2.bias.data.zero_()
        self.l3.weight = nn.init.trunc_normal_(
            self.l3.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l3.bias.data.zero_()
        self.l4.module.weight = nn.init.trunc_normal_(
            self.l4.module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l4.module.bias.data.zero_()
        self.l5.weight = nn.init.trunc_normal_(
            self.l5.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l5.bias.data.zero_()
        self.l6.module.weight = nn.init.trunc_normal_(
            self.l6.module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l6.module.bias.data.zero_()
        self.l7.weight = nn.init.trunc_normal_(
            self.l7.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l7.bias.data.zero_()


class TransposeLayer(nn.Module):
    def __init__(self, dim0, dim1):
        super(TransposeLayer, self).__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x):
        return x.transpose(self.dim0, self.dim1)


class TCGAN_Generator(nn.Module):
    def __init__(
        self,
        input_shape=(60, 6),
        noise_shape=100,
        n_layers=4,
        kernel_size=10,
        strides=2,
        g_units_base=32,
        device="cpu",
        batch_1_correction: bool = False,
    ):
        """The TCGAN generator is designed to create time series data using a
        convolutional neural network (CNN) architecture. It takes a latent vector
        input and outputs a time series.
        Parameters
        ----------
        input_shape : tuple, optional
            Shape of the input time series data, by default (60, 6)
        noise_shape : int, optional
            Shape of the noise vector, by default 100
        n_layers : int, optional
            Number of convolutional layers, by default 4
        kernel_size : int, optional
            Size of the convolutional kernel, by default 10
        strides : int, optional
            Stride size for the convolutional layers, by default 2
        g_units_base : int, optional
            Base number of units for the generator, by default 32
        device : str, optional
            Device to run the model on, by default 'cpu'
        batch_1_correction: bool, optional
            whether to use the IgnoreWhenBatch1 wrapper for batchnorm layers
            to avoid issues when batch size is 1, by default False
        """
        super(TCGAN_Generator, self).__init__()
        self.input_shape = input_shape
        self.noise_shape = noise_shape
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.strides = strides
        self.g_units_base = g_units_base
        self.device = device

        self.calculate_constants()

        self.l1 = nn.Linear(
            noise_shape,
            self.layer_steps[0] * self.conv_units[0] * 2,
            device=self.device,
        )
        self.l2 = IgnoreWhenBatch1(
            nn.BatchNorm1d(
                self.layer_steps[0] * self.conv_units[0] * 2, device=self.device
            ),
            active=batch_1_correction,
        )

        self.l3 = nn.ConvTranspose1d(
            self.conv_units[0] * 2,
            self.conv_units[0],
            self.kernel_size,
            stride=self.strides,
            padding=4,
            device=self.device,
        )
        self.l4 = IgnoreWhenBatch1(
            nn.BatchNorm1d(self.conv_units[0], device=device), active=batch_1_correction
        )

        self.l5 = nn.ConvTranspose1d(
            self.conv_units[0],
            self.conv_units[1],
            self.kernel_size,
            stride=self.strides,
            padding=4,
            device=self.device,
        )
        self.l6 = IgnoreWhenBatch1(
            nn.BatchNorm1d(self.conv_units[1], device=device), active=batch_1_correction
        )

        self.l7 = nn.ConvTranspose1d(
            self.conv_units[1],
            self.conv_units[2],
            self.kernel_size,
            stride=self.strides,
            padding=4,
            device=self.device,
        )
        self.l8 = IgnoreWhenBatch1(
            nn.BatchNorm1d(self.conv_units[2], device=self.device),
            active=batch_1_correction,
        )

        self.l9 = nn.ConvTranspose1d(
            self.conv_units[2],
            self.conv_units[3],
            self.kernel_size,
            stride=self.strides,
            padding=6,
            output_padding=0,
            device=self.device,
        )

        self.initweights()

    def forward(self, x):
        x = self.l1(x)
        x = self.l2(x)
        x = F.relu(x)
        x = x.reshape(x.shape[0], self.layer_steps[0], self.conv_units[0] * 2)
        x = torch.transpose(x, 1, 2)
        x = self.l3(x)
        x = self.l4(x)
        x = F.relu(x)
        x = self.l5(x)
        x = self.l6(x)
        x = F.relu(x)
        x = self.l7(x)
        x = self.l8(x)
        x = F.relu(x)
        x = self.l9(x)
        return x

    def calculate_constants(self):
        steps = self.input_shape[0]
        layer_steps = [steps]
        for i in range(self.n_layers):
            layer_steps.append(
                int(np.ceil(float(layer_steps[-1]) / float(self.strides)))
            )
        layer_steps.reverse()
        self.layer_steps = layer_steps

        conv_units = []
        if self.n_layers > 1:
            conv_units.append(self.g_units_base)
            for _ in range(self.n_layers - 2):  # minus the first and the last layers
                conv_units.append(conv_units[-1] * 2)
        conv_units.reverse()
        # the last layer must be aligned to the number of dimensions of input.
        conv_units.append(self.input_shape[-1])
        self.conv_units = conv_units

        units = [32]
        for _ in range(self.n_layers - 1):  # exclude the first layer.
            units.append(units[-1] * 2)
        self.units = units

    def initweights(self):
        self.l1.weight = nn.init.trunc_normal_(
            self.l1.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l1.bias.data.zero_()
        self.l2.module.weight = nn.init.trunc_normal_(
            self.l2.module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l2.module.bias.data.zero_()
        self.l3.weight = nn.init.trunc_normal_(
            self.l3.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l3.bias.data.zero_()
        self.l4.module.weight = nn.init.trunc_normal_(
            self.l4.module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l4.module.bias.data.zero_()
        self.l5.weight = nn.init.trunc_normal_(
            self.l5.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l5.bias.data.zero_()
        self.l6.module.weight = nn.init.trunc_normal_(
            self.l6.module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l6.module.bias.data.zero_()
        self.l7.weight = nn.init.trunc_normal_(
            self.l7.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l7.bias.data.zero_()
        self.l8.module.weight = nn.init.trunc_normal_(
            self.l8.module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l8.module.bias.data.zero_()
        self.l9.weight = nn.init.trunc_normal_(
            self.l9.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l9.bias.data.zero_()


class TCGAN_Encoder(nn.Module):
    def __init__(
        self,
        input_shape=(60, 6),
        noise_shape=100,
        n_layer=4,
        kernel_size=10,
        strides=2,
        g_units_base=32,
        device="cpu",
        batch_1_correction: bool = False,
    ):
        """The TCGAN discriminator is designed to ecode time series data using a
        convolutional neural network (CNN) architecture. It takes a time series input
        and outputs a classification score.
        Parameters
        ----------
        input_shape : tuple, optional
            Shape of the input time series data, by default (60, 6)
        noise_shape : int, optional
            Shape of the noise vector, by default 100
        n_layer : int, optional
            Number of convolutional layers, by default 4
        kernel_size : int, optional
            Size of the convolutional kernel, by default 10
        strides : int, optional
            Stride size for the convolutional layers, by default 2
        g_units_base : int, optional
            Base number of units for the generator, by default 32
        device : str, optional
            Device to run the model on, by default 'cpu'
        batch_1_correction: bool, optional
            whether to use the IgnoreWhenBatch1 wrapper for batchnorm layers
            to avoid issues when batch size is 1, by default False
        """
        super(TCGAN_Encoder, self).__init__()
        self.input_shape = input_shape
        self.noise_shape = noise_shape
        self.n_layer = n_layer
        self.kernel_size = kernel_size
        self.strides = strides
        self.g_units_base = g_units_base
        self.device = device

        self.calculate_constants()

        self.l1 = nn.Conv1d(
            self.input_shape[-1],
            self.units[0],
            self.kernel_size,
            stride=self.strides,
            padding=6,
            device=self.device,
        )
        self.l2 = nn.Conv1d(
            self.units[0],
            self.units[1],
            self.kernel_size,
            stride=self.strides,
            padding=4,
            device=self.device,
        )
        self.l3 = nn.Conv1d(
            self.units[1],
            self.units[2],
            self.kernel_size,
            stride=self.strides,
            padding=4,
            device=self.device,
        )
        self.l4 = IgnoreWhenBatch1(
            nn.BatchNorm1d(self.units[2], device=self.device), active=batch_1_correction
        )
        self.l5 = nn.Conv1d(
            self.units[2],
            self.units[3],
            self.kernel_size,
            stride=self.strides,
            padding=4,
            device=self.device,
        )
        self.l6 = IgnoreWhenBatch1(
            nn.BatchNorm1d(self.units[3], device=self.device), active=batch_1_correction
        )

        self.initweights()

    def forward(self, x):
        x = self.l1(x)
        x = F.leaky_relu(x, 0.2)
        x = self.l2(x)
        x = F.leaky_relu(x, 0.2)
        x = self.l3(x)
        x = self.l4(x)
        x = F.leaky_relu(x, 0.2)
        x = self.l5(x)
        x = self.l6(x)
        x = F.leaky_relu(x, 0.2)
        x = torch.flatten(x, start_dim=1)
        return x

    def calculate_constants(self):
        steps = self.input_shape[0]
        layer_steps = [steps]
        for i in range(self.n_layer):
            layer_steps.append(
                int(np.ceil(float(layer_steps[-1]) / float(self.strides)))
            )
        layer_steps.reverse()
        self.layer_steps = layer_steps

        conv_units = []
        if self.n_layer > 1:
            conv_units.append(self.g_units_base)
            for _ in range(self.n_layer - 2):  # minus the first and the last layers
                conv_units.append(conv_units[-1] * 2)
        conv_units.reverse()
        # the last layer must be aligned to the number of dimensions of input.
        conv_units.append(self.input_shape[-1])
        self.conv_units = conv_units

        units = [32]
        for _ in range(self.n_layer - 1):  # exclude the first layer.
            units.append(units[-1] * 2)
        self.units = units

    def initweights(self):
        self.l1.weight = nn.init.trunc_normal_(
            self.l1.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l1.bias.data.zero_()
        self.l2.weight = nn.init.trunc_normal_(
            self.l2.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l2.bias.data.zero_()
        self.l3.weight = nn.init.trunc_normal_(
            self.l3.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l3.bias.data.zero_()
        self.l4.module.weight = nn.init.trunc_normal_(
            self.l4.module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l4.module.bias.data.zero_()
        self.l5.weight = nn.init.trunc_normal_(
            self.l5.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l5.bias.data.zero_()
        self.l6.module.weight = nn.init.trunc_normal_(
            self.l6.module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.l6.module.bias.data.zero_()


class GAN(L.LightningModule):
    def __init__(
        self,
        generator: torch.nn.Module,
        discriminator: torch.nn.Module,
        loss_gen: torch.nn.Module,
        loss_dis: torch.nn.Module,
        latent_dim: int = 100,
        generator_weight: float = 1,
        discriminator_weight: float = 1,
        generator_lr: float = 0.0001,
        discriminator_lr: float = 0.0003,
        beta1: float = 0.9,
        beta2: float = 0.999,
        assimetrical_percentage: float = 1,
        toggle: bool = False,
        clip_grad: Union[float, None] = None,
        batch_size: int = 64,
        ema_enabled: bool = False,
        ema_kimg: float = 10.0,
        ema_beta_init: float = 0.999,
        ema_warmup: float = 0.05,
        world_size: int = 1,
    ):
        """The GAN class is designed to train a generator and a discriminator network.
        It is designed to be a base class for GAN training.

        Parameters
        ----------
        generator : torch.nn.Module
            Model of the generator network
        discriminator : torch.nn.Module
            Model of the discriminator network
        loss_gen : torch.nn.Module
            loss function for the generator network
        loss_dis : torch.nn.Module
            loss function for the discriminator network
        latent_dim : int, optional
            latent dimention of the generator for data generation, by default 100
        generator_weight : float, optional
            weight of the generator network, by default 1
        discriminator_weight : float, optional
            weight of the discriminator network, by default 1
        generator_lr : float, optional
            leraning rate of the generator network, by default 0.0001
        discriminator_lr : float, optional
            learning rate of the discriminator network, by default 0.0001
        beta1 : float, optional
            initial beta of the adam optimizer, by default 0.0
        beta2 : float, optional
            final beta of the adam optimizer, by default 0.9
        assimetrical_percentage: float, optional
            percentage of the accuracy that the stops the gradient update of the
            discriminator, by default 1 (always update)
        toggle : bool, optional
            whether to use the toggle mechanism for the optmizers, letting
            only one optimizer active at a time (permit gradient from discriminator
            to flow to the generator), by default False
        clip_grad : Union[float, None], optional
            maximum norm of the gradints, by default None (no clipping)
        ema_enabled : bool, optional
            whether to use the exponential moving average (EMA) of the generator
            (for normal generator application use EMA False), by default False
        batch_size : int, optional
            batch size used for the training (used only for EMA), by default 64
        ema_kimg : float, optional
            number of images for the EMA decay (the higher the slower the update)
        ema_beta_init : float, optional
            initial value of the EMA decay, by default 0.999
        ema_warmup : float, optional
            number of images for the EMA warmup, by default 0.05
        world_size : int, optional
            used for the EMA calculation, by default 1
        """
        super().__init__()
        self.gen = generator
        self.dis = discriminator
        self.loss_gen = loss_gen
        self.loss_dis = loss_dis
        self.latent_dim = latent_dim
        self.discriminator_weight = discriminator_weight
        self.generator_weight = generator_weight
        self.gen_lr = generator_lr
        self.dis_lr = discriminator_lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.assimetrical_percentage = assimetrical_percentage
        self.clip_grad = clip_grad
        self.toggle = toggle

        # EMA Parameters
        self.batch_size = batch_size
        self.ema_enabled = ema_enabled
        self.ema_kimg = ema_kimg
        self.ema_beta_init = ema_beta_init
        self.ema_warmup = ema_warmup
        self.world_size = world_size
        self.global_steps = 0

        if self.ema_enabled:
            # initialize the EMA model
            self.gen_avg_param = [
                p.data.clone().detach().cpu() for p in self.gen.parameters()
            ]

        self.automatic_optimization = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gen(x)

    def train_generator(self, x, y):
        """
        Training step for generator
        1. Sample random noise
        2. Pass noise to generator to
        generate images
        3. Classify generated images using
        the discriminator
        4. Backprop loss
        """

        gen_z = torch.tensor(
            np.random.normal(0, 1, (len(x), self.latent_dim)),
            dtype=torch.float,
            device=self.device,
        )

        gen_imgs = self.gen(gen_z)  # .squeeze()
        fake_validity = self.dis(gen_imgs)

        g_loss = 0
        real_label = torch.full(
            (fake_validity.shape[0], fake_validity.shape[1]),
            1.0,
            dtype=torch.float,
            device=self.device,
        )

        g_loss = self.loss_gen(fake_validity, real_label)

        return g_loss * self.generator_weight

    def train_discriminator(self, x, y):
        """
        Training step for discriminator
        1. Get real images
        2. Create random noise
        3. Get fake images from generator
        4. Predict probabilities of actual images
        5. Predict probabilities of fake images
        6. Calculate loss for real and fake images
        7. Backprop loss
        """

        real_imgs = x.type(torch.float)
        z = torch.tensor(
            np.random.normal(0, 1, (len(x), self.latent_dim)),
            dtype=torch.float,
            device=self.device,
        )

        # real_imgs = real_imgs.to(self.device)
        # z = z.to(self.device)

        fake_imgs = self.gen(z).detach()  # .squeeze()

        real_validity = self.dis(real_imgs)
        fake_validity = self.dis(fake_imgs)

        d_loss = 0
        real_label = torch.full(
            (real_validity.shape[0], real_validity.shape[1]),
            1.0,
            dtype=torch.float,
            device=self.device,
        )
        fake_label = torch.full(
            (real_validity.shape[0], real_validity.shape[1]),
            0.0,
            dtype=torch.float,
            device=self.device,
        )
        d_real_loss = self.loss_dis(real_validity, real_label)
        d_fake_loss = self.loss_dis(fake_validity, fake_label)

        d_loss = d_real_loss + d_fake_loss

        # check accuracy
        real_prob = torch.sigmoid(real_validity)
        fake_prob = torch.sigmoid(fake_validity)

        y_cat = torch.cat((real_label, fake_label), axis=0)
        y_pred = torch.cat((real_prob, fake_prob), axis=0)
        accuracy = torch.mean(((y_pred > 0.5).double() == y_cat).double())

        return d_loss * self.discriminator_weight, accuracy

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        x, y = batch
        opt1, opt2 = self.optimizers()

        if self.toggle:
            self.toggle_optimizer(opt2)
        d_loss, d_acc = self.train_discriminator(x, y)
        self.log("train_discriminator_loss", d_loss)
        self.log("train_discriminator_accuracy", d_acc)
        if d_acc <= self.assimetrical_percentage:
            self.manual_backward(d_loss)
            if self.clip_grad is not None:
                self.clip_gradients(
                    opt2,
                    gradient_clip_val=self.clip_grad,
                    gradient_clip_algorithm="norm",
                )
            opt2.step()
            opt2.zero_grad()
        if self.toggle:
            self.untoggle_optimizer(opt2)
            self.toggle_optimizer(opt1)

        g_loss = self.train_generator(x, y)
        self.log("train_generator_loss", g_loss)
        self.manual_backward(g_loss)
        if self.clip_grad is not None:
            self.clip_gradients(
                opt1, gradient_clip_val=self.clip_grad, gradient_clip_algorithm="norm"
            )
        opt1.step()
        opt1.zero_grad()
        if self.toggle:
            self.untoggle_optimizer(opt1)

    def on_train_epoch_end(self):
        opt1, opt2 = self.optimizers()
        opt1.zero_grad()
        opt2.zero_grad()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.global_steps += 1
        if self.ema_enabled:
            self.update_ema()

    def update_ema(self):
        # Número de imagens vistas até agora
        cur_nimg = self.batch_size * self.world_size * self.global_steps
        ema_nimg = self.ema_kimg * 1000

        # Aplica warmup se necessário
        if self.ema_warmup != 0:
            ema_nimg = min(ema_nimg, cur_nimg * self.ema_warmup)
            ema_beta = 0.5 ** (
                float(self.batch_size * self.world_size) / max(ema_nimg, 1e-8)
            )
        else:
            ema_beta = self.ema_beta_init

        for p, avg_p in zip(self.gen.parameters(), self.gen_avg_param):
            avg_p.mul_(ema_beta).add_((1.0 - ema_beta), p.data.cpu())

    def get_avg_generator(self):
        """
        Retorna uma cópia da rede geradora com os parâmetros EMA.
        Se o EMA estiver desativado, retorna a geradora normal.
        """
        if not self.ema_enabled:
            return self.gen

        avg_gen = deepcopy(self.gen).cpu()
        for p, avg_p in zip(avg_gen.parameters(), self.gen_avg_param):
            p.data.copy_(avg_p)
        return avg_gen

    def configure_optimizers(self):
        opt_g = optim.Adam(
            self.gen.parameters(), lr=self.gen_lr, betas=(self.beta1, self.beta2)
        )
        opt_d = optim.Adam(
            self.dis.parameters(), lr=self.dis_lr, betas=(self.beta1, self.beta2)
        )

        return [opt_g, opt_d], []

    def validation_step(self, batch, batch_idx) -> torch.Tensor:
        x, y = batch

        g_loss = self.train_generator(x, y)
        self.log("validation_generator_loss", g_loss)
        d_loss, d_accuracy = self.train_discriminator(x, y)
        self.log("validation_discriminator_loss", d_loss)
        self.log("validation_discriminator_accuracy", d_accuracy)

    def sample(self, x):
        with torch.no_grad():
            self.eval()
            z = torch.tensor(
                np.random.normal(0, 1, (x, self.latent_dim)),
                dtype=torch.float,
                device=self.device,
            )
            return self.gen(z).cpu()


class GenericalDiscriminator(nn.Module):
    """A generic discriminator module that combines a backbone and a head network.

    This class serves as a flexible discriminator for GAN architectures,
    allowing users to define custom feature extractors (backbones) and
    classification heads.

    Parameters
    ----------
    backbone : torch.nn.Module
        Feature extractor network that processes the input data.
    head : torch.nn.Module
        Classification or regression head that receives the processed features.
    flatten : bool, optional
        Whether to flatten the backbone output before passing it to the head,
        by default False.

    Methods
    -------
    forward(x: torch.Tensor) -> torch.Tensor
        Passes the input through the backbone, optionally flattens it,
        and forwards it to the head.
    """

    def __init__(self, backbone: nn.Module, head: nn.Module, flatten: bool = False):
        super().__init__()
        self.flatten = flatten
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        x = self.backbone(x)
        if self.flatten:
            x = torch.flatten(x, start_dim=1)
        x = self.head(x)
        return x


class GenericalGenerator(nn.Module):
    """A generic generator module composed of a backbone and an optional head.

    This class provides a flexible generator architecture where a backbone
    network (e.g., transformer, CNN, or MLP) processes latent or conditioning
    inputs and reshapes the output to a target shape. It supports an optional
    unsqueeze operation and a head for additional transformations.

    Parameters
    ----------
    backbone : torch.nn.Module
        Core generator network responsible for producing the main output features.
    output_shape : list
        Target shape of the generated output tensor.
    head : torch.nn.Module, optional
        Additional module applied after the backbone for final processing,
        by default None.
    unsqueeze_dim : Union[int, None], optional
        Dimension along which to unsqueeze the input tensor before passing
        it to the backbone, by default None.

    Methods
    -------
    forward(x: torch.Tensor) -> torch.Tensor
        Optionally unsqueezes the input, processes it through the backbone
        (and optional head), and reshapes the output to the desired shape.
    """

    def __init__(
        self,
        backbone: nn.Module,
        output_shape: list,
        head: nn.Module = None,
        unsqueeze_dim: Union[int, None] = None,
    ):
        super().__init__()
        self.unsqueeze_dim = unsqueeze_dim
        self.backbone = backbone
        self.output_shape = output_shape
        self.head = head

    def forward(self, x):
        if self.unsqueeze_dim is not None:
            x = x.unsqueeze(dim=self.unsqueeze_dim)

        x = self.backbone(x)

        if self.head is not None:
            x = self.head(x)

        x = x.reshape(self.output_shape)
        return x
