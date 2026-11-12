"""The same main-service exit contract for Conv1d/Conv3d temporal sources."""

from tests.service.test_combination_service_exit import (  # noqa: F401
    test_temporal_service_exit_recovers_exact_progress,
)
from tests.service.test_cnn_temporal_nd_api import (  # noqa: F401
    sample,
    trained_source,
    request_body,
)
