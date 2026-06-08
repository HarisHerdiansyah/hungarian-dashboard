import numpy as np
from scipy.optimize import linear_sum_assignment


def hungarian_method(cost_mtx, worker=None, task=None):
  cost = np.array(cost_mtx)
  row_index, col_index = linear_sum_assignment(cost)

  assignment_result = {}
  total_cost = 0

  for b, k in zip(row_index, col_index):
    w = worker[b] if worker else f'Worker-{b + 1}'
    t = task[k] if task else f'Task-{k + 1}'

    assignment_result[w] = t
    total_cost += cost[b][k]

  return assignment_result, total_cost


def main():
  pass


if __name__ == '__main__':
  main()
