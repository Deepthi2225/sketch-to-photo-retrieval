import torch
import torch.nn as nn
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1


class BaselineSiameseNet(nn.Module):
    """
    Fully-shared Siamese baseline with a single backbone for both modalities.
    """

    def __init__(self, pretrained='vggface2'):
        super().__init__()
        self.backbone = InceptionResnetV1(pretrained=pretrained)
        self.backbone.dropout = nn.Dropout(0.5)

    def _encode(self, x):
        emb = self.backbone(x)
        return F.normalize(emb, p=2, dim=1)

    def forward_sketch(self, x):
        return self._encode(x)

    def forward_photo(self, x):
        return self._encode(x)

    def forward(self, sketch, photo, neg_photo=None):
        emb_sketch = self.forward_sketch(sketch)
        emb_photo = self.forward_photo(photo)

        if neg_photo is not None:
            emb_neg_photo = self.forward_photo(neg_photo)
            return emb_sketch, emb_photo, emb_neg_photo

        return emb_sketch, emb_photo


if __name__ == '__main__':
    model = BaselineSiameseNet()
    print('Baseline model created successfully.')

    s = torch.randn(2, 3, 160, 160)
    p = torch.randn(2, 3, 160, 160)
    n = torch.randn(2, 3, 160, 160)

    s_emb, p_emb, n_emb = model(s, p, n)
    print(f'Sketch embedding shape: {s_emb.shape}')
    print(f'Photo embedding shape: {p_emb.shape}')
    print(f'Negative embedding shape: {n_emb.shape}')
