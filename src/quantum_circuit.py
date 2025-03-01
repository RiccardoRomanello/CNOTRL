import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import List, Optional
import galois
import subprocess
import re
import os
import time


class QuantumCircuit(gym.Env):

    def __init__(self, cardinality, init_steps_limit=None, episode_steps_limit=None):
        super().__init__()
        self.render_mode = None
        self.identity = np.identity(cardinality, dtype=np.uint8)
        self.cardinality = cardinality
        self.solved_matrices = 0
        self.mean_solved_matrices = []
        # We insert the curriculum counter to implement a scalable level of difficulty. The first element in
        # the curriculum threshold list specifies the training over upper triangular, the second over lower triangular
        # and the third over permutation matrices. The 4th indicates a mixing train over all the three easy cases
        self.episode_counter = 0
        self.curriculum_thresholds = [1000, 2000, 3000, 6000, 10000, 20000, 50000]

        self.action_space = spaces.Discrete(self.cardinality * (self.cardinality - 1))
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(1, cardinality, cardinality), dtype=np.uint8)

        self.max_init_permutations = init_steps_limit if init_steps_limit is not None else pow(self.cardinality, 2)

        self.state = np.array([np.identity(self.cardinality, dtype=np.uint8)], dtype=np.uint8)

        self.valid_actions = np.concatenate((np.stack(np.triu_indices(self.cardinality, k=1), axis=-1),
                                             np.stack(np.tril_indices(self.cardinality, k=-1), axis=-1)))
        self.valid_actions = [str(move) for move in self.valid_actions]

        self.init_operations = []
        self.correct_lines = self._get_correct_lines()
        self.operations_count = 0
        self.max_episode_steps = episode_steps_limit if episode_steps_limit is not None else pow(self.cardinality, 2)
        self.reset()

    def action_masks(self) -> List[bool]:
        correctness_mask = [self.correct_lines[v[0]] or self.correct_lines[v[1]] for v in self.valid_actions]

        is_lower_triangular = np.allclose(self.state[0], np.tril(self.state[0]))
        is_upper_triangular = np.allclose(self.state[0], np.triu(self.state[0]))

        if is_lower_triangular:
            lower_mask = [v[0] > v[1] for v in self.valid_actions]
        else:
            lower_mask = [True] * len(self.valid_actions)

        if is_upper_triangular:
            upper_mask = [v[0] < v[1] for v in self.valid_actions]
        else:
            upper_mask = [True] * len(self.valid_actions)

        return [correctness_mask[i] and upper_mask[i] and lower_mask[i] for i in range(len(self.valid_actions))]

    """
    Output finale
    La funzione restituisce una lista di booleani, dove:
        True indica che l'azione è consentita.
        False indica che l'azione è vietata.
    """

    def apply_operator(self, indices):
        self.state[0, indices[0]] = np.logical_xor(self.state[0, indices[0]], self.state[0, indices[1]])
        self.correct_lines = self._get_correct_lines()

    def nd_ones(self, matrix):
        n = self.cardinality
        ones = 0
        for i in range(n):
            for j in range(n):
                if i != j and matrix[i][j] == 1:
                    ones += 1
        return ones

    def step(self, action):
        reward = 0
        self.operations_count += 1

        correct_lines_count_t0 = self.correct_lines.sum()
        # Counting the correct lines BEFORE applying the operator
        hamming_distance_t0 = np.logical_xor(self.state[0], self.identity).sum()
        # Counting the hamming distance over the entire matrix BEFORE applying the operator

        d_ones_t0 = float(np.trace(self.state[0]))
        nd_ones_t0 = float(self.nd_ones(self.state[0]))
        # Counting the number of 1s on the diagonal and the number of 1s
        # out of the diagonal of the matrix BEFORE applying the operator
        """
                Application of the operator
        """

        pair = self.valid_actions[action]
        pair = pair[1:-1]
        first = pair.split(' ')[0]
        second = pair.split(' ')[1]
        indices = [int(first), int(second)]
        self.apply_operator(indices)

        # Triangular check
        is_lower_triangular = np.allclose(self.state[0], np.tril(self.state[0]))
        is_upper_triangular = np.allclose(self.state[0], np.triu(self.state[0]))

        hamming_distance_t1 = np.logical_xor(self.state[0], self.identity).sum()
        # Counting the hamming distance over the entire matrix AFTER applying the operator
        correct_lines_count_t1 = self.correct_lines.sum()
        # Counting the correct lines AFTER applying the operator

        d_ones_t1 = float(np.trace(self.state[0]))
        nd_ones_t1 = float(self.nd_ones(self.state[0]))
        # Counting the number of 1s on the diagonal and the number of 1s
        # out of the diagonal of the matrix BEFORE applying the operator

        """
        OPTION 8 : 9/01/2025
        """

        if hamming_distance_t1 == 0:
            reward = 0.7
            self.solved_matrices += 1
            self.mean_solved_matrices.append(self.operations_count)
            # identity
        elif hamming_distance_t1 != hamming_distance_t0:
            reward = 0.2 * float(d_ones_t1 - d_ones_t0) / float(self.cardinality) - 0.1 * (
                    nd_ones_t1 - nd_ones_t0) / float(pow(
                self.cardinality, 2))
        else:
            reward = - 0.001 / float(pow(self.cardinality, 2))

        return self.state, reward, hamming_distance_t1 == 0, self.operations_count >= self.max_episode_steps, {}

    def _get_correct_lines(self):
        return np.logical_xor(self.state[0], self.identity).sum(axis=1) == 0

    """
    MATRICI CON GALOIS
    """

    def galois_inv(self):
        n = self.cardinality
        global galois_m
        invertible = False
        GF2 = galois.GF(2)
        while not invertible:
            galois_m = GF2.Random((n, n))
            try:
                _ = np.linalg.inv(galois_m)
                invertible = True
            except Exception as e:
                invertible = False
        return galois_m

    def reset(self, seed=None, options=None):

        # Update the curriculum counter by 1
        self.episode_counter += 1
        self.operations_count = 0

        if self.episode_counter < self.curriculum_thresholds[0]:
            # Upper triangular case
            matrix = np.triu(np.random.randint(0, 2, (self.cardinality, self.cardinality)))
            np.fill_diagonal(matrix, 1)
            self.state[0] = matrix

        elif self.episode_counter < self.curriculum_thresholds[1]:
            # Lower triangular case
            matrix = np.tril(np.random.randint(0, 2, (self.cardinality, self.cardinality)))
            np.fill_diagonal(matrix, 1)
            self.state[0] = matrix

        elif self.episode_counter < self.curriculum_thresholds[2]:
            # Permutation case
            self.state[0] = np.random.permutation(np.eye(self.cardinality, dtype=np.uint8))

        elif self.episode_counter < self.curriculum_thresholds[3]:
            # Multi-curriculum
            j = np.random.randint(1, 4)
            if j == 1:
                self.state[0] = np.triu(np.random.randint(0, 2, (self.cardinality, self.cardinality)))
            elif j == 2:
                self.state[0] = np.tril(np.random.randint(0, 2, (self.cardinality, self.cardinality)))
            else:
                self.state[0] = np.random.permutation(np.eye(self.cardinality, dtype=np.uint8))

        else:
            # General case: the number of xor applied to the identity will be increasingly higher
            # according to the number of episodes done yet
            self.state[0] = np.identity(self.cardinality, dtype=np.uint8)
            rng = np.random.default_rng(seed)

            if self.episode_counter < self.curriculum_thresholds[4]:
                operation_limit = round(self.cardinality / 2)
            elif self.episode_counter < self.curriculum_thresholds[5]:
                operation_limit = self.cardinality
            elif self.episode_counter < self.curriculum_thresholds[6]:
                operation_limit = round(self.cardinality * np.log2(self.cardinality) )
            else:
                operation_limit = round(self.cardinality * self.cardinality)

            self.init_operations = [rng.choice(self.cardinality, size=2, replace=False) for i in
                                    range(rng.choice(operation_limit) + 1)]
            for p in self.init_operations:
                self.apply_operator(p)
        return self.state, {}


class NonCurriculumQuantumCircuit(QuantumCircuit):
    def reset(self, seed=None, options=None):
        self.operations_count = 0
        rng = np.random.default_rng(seed)

        self.state[0] = np.identity(self.cardinality, dtype=np.uint8)

        self.init_operations = [rng.choice(self.cardinality, size=2, replace=False) for i in
                                range(rng.choice(self.max_init_permutations) + 1)]

        for p in self.init_operations:
            self.apply_operator(p)

        return self.state, {}


if __name__ == '__main__':
    env = QuantumCircuit(8, )
    print(env.state)
    terminated = False
    count = 0
    while not terminated:
        action = env.action_space.sample()
        mask = env.action_masks()
        print(action, env.valid_actions[action])
        state, reward, terminated, truncated, info = env.step(action)
        print(state, reward, terminated, truncated, info)
        count += 1
    print(count)
