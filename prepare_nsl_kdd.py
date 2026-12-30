"""Add column names to the official NSL-KDD text files so that ids_data.py can read them.

Usage: python prepare_nsl_kdd.py <folder with KDDTrain+.txt and KDDTest+.txt> <output folder>
"""
import os
import sys

import pandas as pd

NAMES = (
    "duration protocol_type service flag src_bytes dst_bytes land wrong_fragment urgent hot num_failed_logins "
    "logged_in num_compromised root_shell su_attempted num_root num_file_creations num_shells num_access_files "
    "num_outbound_cmds is_host_login is_guest_login count srv_count serror_rate srv_serror_rate rerror_rate "
    "srv_rerror_rate same_srv_rate diff_srv_rate srv_diff_host_rate dst_host_count dst_host_srv_count "
    "dst_host_same_srv_rate dst_host_diff_srv_rate dst_host_same_src_port_rate dst_host_srv_diff_host_rate "
    "dst_host_serror_rate dst_host_srv_serror_rate dst_host_rerror_rate dst_host_srv_rerror_rate class difficulty"
).split()

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for name, target in (("KDDTrain+.txt", "nsl_train.csv"), ("KDDTest+.txt", "nsl_test.csv")):
        data = pd.read_csv(os.path.join(src, name), header=None, names=NAMES)
        data.to_csv(os.path.join(out, target), index=False)
        print(target, data.shape)
