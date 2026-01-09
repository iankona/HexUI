import os
dirpath = os.path.dirname(__file__)
import sys
sys.path.append(dirpath+"\\ttks")
sys.path.append(dirpath+"\\libs")
sys.path.append(dirpath+"\\libu")
sys.path.append(dirpath+"\\liby")
os.environ["TK_LIBRARY"] = dirpath+"\\ttks\\tcl\\tk8.6"
os.environ["TCL_LIBRARY"] = dirpath+"\\ttks\\tcl\\tcl8.6"

import tkinter as tk

tk._test()

