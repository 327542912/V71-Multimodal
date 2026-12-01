"""Image adapter placeholder.

A real implementation must add decoding, preprocessing, encoder selection,
and reproducible model/version metadata. No image encoder is shipped here.
"""
class ImageAdapter:
    modality = "image"

    def normalize(self, payload, **metadata):
        raise NotImplementedError("Image encoder/decoder integration is not implemented yet")
