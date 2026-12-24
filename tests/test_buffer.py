import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from utils.buffer import Buffer


@pytest.mark.parametrize('with_task_labels', [True, False])
def test_get_data_mask_task_out_not_full(with_task_labels):
    # 4 samples in a buffer of size 10: two from task 0 and two from task 1
    buffer = Buffer(10)
    buffer.add_data(examples=torch.ones(4, 3),
                    labels=torch.tensor([0, 1, 2, 3]),
                    task_labels=torch.tensor([0, 0, 1, 1]) if with_task_labels else None)

    data = buffer.get_data(4, mask_task_out=1, cpt=2)
    assert data[0].shape[0] == 2
    assert (data[0] == 1).all()
    assert sorted(data[1].tolist()) == [0, 1]

    data = buffer.get_data(4, mask_task_out=0, cpt=2)
    assert data[0].shape[0] == 2
    assert sorted(data[1].tolist()) == [2, 3]
