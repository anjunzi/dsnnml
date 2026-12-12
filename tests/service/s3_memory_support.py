"""Fixed-version SDK boundary for synthetic publication acceptance; no network."""

import io

from botocore.exceptions import ClientError


class MemoryS3:
    """SDK boundary only: enforce conditional writes and exact fixed versions."""

    def __init__(self):
        self.objects = {}
        self.puts = []
        self.fail_card_once = True

    def put_object(self, **request):
        key = request["Key"]
        assert request["IfNoneMatch"] == "*"
        self.puts.append(key)
        if key.endswith("model_card.json") and self.fail_card_once:
            self.fail_card_once = False
            raise ClientError({"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")
        if key in self.objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}, "ResponseMetadata": {"HTTPStatusCode": 412}}, "PutObject")
        payload = request["Body"].read()
        assert len(payload) == request["ContentLength"]
        self.objects[key] = payload
        return {"VersionId": "fixed-v1"}

    def get_object(self, **request):
        assert request["VersionId"] == "fixed-v1"
        payload = self.objects[request["Key"]]
        return {"VersionId": "fixed-v1", "ContentLength": len(payload), "Body": io.BytesIO(payload)}

    def head_object(self, **request):
        return {"VersionId": "fixed-v1", "ContentLength": len(self.objects[request["Key"]])}

    def close(self):
        pass
