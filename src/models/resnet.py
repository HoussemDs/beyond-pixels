"""3D ResNet-18 classifier used as the CNN baseline."""


def build_resnet18(in_ch=1, n_classes=2, dropout=0.0):
    """MONAI 3D ResNet-18. dropout > 0 puts a Dropout layer before the final linear layer (arm R1); the state-dict keys
    then change (fc.1.*), so a checkpoint must be loaded with the same dropout value."""
    from monai.networks.nets import resnet18

    model = resnet18(spatial_dims=3, n_input_channels=in_ch, num_classes=n_classes)
    if dropout > 0:
        import torch.nn as nn

        model.fc = nn.Sequential(nn.Dropout(dropout), model.fc)
    return model
