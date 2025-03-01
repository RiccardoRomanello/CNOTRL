from gymnasium.envs.registration import register
from src.quantum_circuit import QuantumCircuit
from src.quantum_circuit import NonCurriculumQuantumCircuit

register(
    id='quantum_env_xor-v0',
    entry_point='src:QuantumCircuit',
)
register(
    id='quantum_env_xor-no_curriculum-v0',
    entry_point='src:NonCurriculumQuantumCircuit',
)