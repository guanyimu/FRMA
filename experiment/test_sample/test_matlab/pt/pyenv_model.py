import torch
import torch.nn as nn
from algorithm.utils.folder_process import get_installed_location
import os

def test_MYLOG():
    MYLOG("Hello world")


def load_model(path):
    model = torch.load(path)
    return model


def predict(model, x):
    return model(x)


if __name__ == '__main__':
    model = load_model(os.path.join(get_installed_location(), 'test', 'test_matlab', 'pt', 'actor_net.pt'))
    predict(model, torch.rand(1, 5219))

    MYLOG()
    MYLOG()