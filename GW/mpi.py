# -*- coding: utf-8 -*-
"""MPI 通信器，全包共用（对应原 GW.py 的 comm/size/rank 全局变量）。"""
from mpi4py import MPI

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()
