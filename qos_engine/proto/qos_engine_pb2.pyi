from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class SubmitCircuitRequest(_message.Message):
    __slots__ = ("qasm_string",)
    QASM_STRING_FIELD_NUMBER: _ClassVar[int]
    qasm_string: str
    def __init__(self, qasm_string: _Optional[str] = ...) -> None: ...

class SubmitCircuitResponse(_message.Message):
    __slots__ = ("job_id", "status")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    status: str
    def __init__(self, job_id: _Optional[str] = ..., status: _Optional[str] = ...) -> None: ...

class GetQueueStatusRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class JobStatus(_message.Message):
    __slots__ = ("job_id", "status", "arrival_time")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    ARRIVAL_TIME_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    status: str
    arrival_time: float
    def __init__(self, job_id: _Optional[str] = ..., status: _Optional[str] = ..., arrival_time: _Optional[float] = ...) -> None: ...

class GetQueueStatusResponse(_message.Message):
    __slots__ = ("pending_jobs", "completed_jobs")
    PENDING_JOBS_FIELD_NUMBER: _ClassVar[int]
    COMPLETED_JOBS_FIELD_NUMBER: _ClassVar[int]
    pending_jobs: _containers.RepeatedCompositeFieldContainer[JobStatus]
    completed_jobs: _containers.RepeatedCompositeFieldContainer[JobStatus]
    def __init__(self, pending_jobs: _Optional[_Iterable[_Union[JobStatus, _Mapping]]] = ..., completed_jobs: _Optional[_Iterable[_Union[JobStatus, _Mapping]]] = ...) -> None: ...

class CancelJobRequest(_message.Message):
    __slots__ = ("job_id",)
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    def __init__(self, job_id: _Optional[str] = ...) -> None: ...

class CancelJobResponse(_message.Message):
    __slots__ = ("job_id", "cancelled", "status")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    CANCELLED_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    cancelled: bool
    status: str
    def __init__(self, job_id: _Optional[str] = ..., cancelled: _Optional[bool] = ..., status: _Optional[str] = ...) -> None: ...

class GetEngineMetricsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetEngineMetricsResponse(_message.Message):
    __slots__ = ("pending_count", "completed_count", "failed_count", "cancelled_count", "total_submitted", "avg_service_time_s")
    PENDING_COUNT_FIELD_NUMBER: _ClassVar[int]
    COMPLETED_COUNT_FIELD_NUMBER: _ClassVar[int]
    FAILED_COUNT_FIELD_NUMBER: _ClassVar[int]
    CANCELLED_COUNT_FIELD_NUMBER: _ClassVar[int]
    TOTAL_SUBMITTED_FIELD_NUMBER: _ClassVar[int]
    AVG_SERVICE_TIME_S_FIELD_NUMBER: _ClassVar[int]
    pending_count: int
    completed_count: int
    failed_count: int
    cancelled_count: int
    total_submitted: int
    avg_service_time_s: float
    def __init__(self, pending_count: _Optional[int] = ..., completed_count: _Optional[int] = ..., failed_count: _Optional[int] = ..., cancelled_count: _Optional[int] = ..., total_submitted: _Optional[int] = ..., avg_service_time_s: _Optional[float] = ...) -> None: ...
