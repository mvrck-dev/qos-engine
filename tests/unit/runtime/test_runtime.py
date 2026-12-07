from qos_engine.runtime.knitter import Knitter, KnitTask


def test_unbundle_preserves_per_qernel_counts():
    knitter = Knitter()
    bundled = {"000111": 25, "111000": 75}

    results = knitter.unbundle(bundled, qernel_sizes=[3, 3])

    assert results == [{"000": 25, "111": 75}, {"111": 25, "000": 75}]


def test_knit_tensor_product():
    knitter = Knitter(num_workers=1)
    tasks = [
        KnitTask("a", {"0": 80, "1": 20}, num_qubits=1, cut_index=0),
        KnitTask("b", {"00": 50, "11": 50}, num_qubits=2, cut_index=1),
    ]

    distribution = knitter.knit(tasks, original_num_qubits=3)

    assert sum(distribution.values()) == 1.0
    assert set(distribution) == {"000", "011", "100", "111"}
