"""Video adapter placeholder; no video encoder is shipped in this version."""
class VideoAdapter:
    modality = "video"

    def normalize(self, payload, **metadata):
        raise NotImplementedError("Video frame/audio synchronization is not implemented yet")
