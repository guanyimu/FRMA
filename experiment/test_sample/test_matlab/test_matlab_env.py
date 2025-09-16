import matlab.engine
import sys
from algorithm.utils.folder_process import get_installed_location
import os
import numpy as np
import time

start = time.time()

fusion_path = get_installed_location()

eng = matlab.engine.start_matlab()
eng.addpath(eng.genpath(os.path.join(fusion_path, 'nuclear')))
eng.addpath(eng.genpath(os.path.join(fusion_path, 'test')))

eng.test_env()

end = time.time()
MYLOG(end-start)