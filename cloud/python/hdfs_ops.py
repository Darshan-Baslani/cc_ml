#!/usr/bin/env python3
import sys
import subprocess

"""
hdfs_ops.py is a Python utility to perform basic HDFS operations
(mkdir, put, get, ls) by wrapping standard Hadoop CLI commands.
"""

def run_hdfs_cmd(cmd_list):
    full_cmd = ["hdfs", "dfs"] + cmd_list
    try:
        result = subprocess.run(full_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {' '.join(full_cmd)}", file=sys.stderr)
        print(e.stderr, file=sys.stderr)
        sys.exit(e.returncode)

def print_usage_and_exit():
    print("Usage: python3 hdfs_ops.py <operation> [args]")
    print("Operations:")
    print("  mkdir <hdfs-dir-path>                    - Create a new directory in HDFS")
    print("  put   <local-src-path> <hdfs-dest-path>  - Copy file from local FS to HDFS")
    print("  get   <hdfs-src-path> <local-dest-path>  - Copy file from HDFS to local FS")
    print("  ls    <hdfs-dir-path>                    - List contents of a directory in HDFS")
    sys.exit(1)

def main():
    if len(sys.argv) < 2:
        print_usage_and_exit()

    operation = sys.argv[1].lower()

    if operation == "mkdir":
        if len(sys.argv) < 3:
            print("Usage: python3 hdfs_ops.py mkdir <hdfs-dir-path>")
            sys.exit(1)
        hdfs_dir = sys.argv[2]
        run_hdfs_cmd(["-mkdir", "-p", hdfs_dir])
        print(f"Directory created successfully in HDFS: {hdfs_dir}")

    elif operation == "put":
        if len(sys.argv) < 4:
            print("Usage: python3 hdfs_ops.py put <local-src-path> <hdfs-dest-path>")
            sys.exit(1)
        local_src = sys.argv[2]
        hdfs_dest = sys.argv[3]
        run_hdfs_cmd(["-put", "-f", local_src, hdfs_dest])
        print(f"File copied from local: {local_src} to HDFS: {hdfs_dest}")

    elif operation == "get":
        if len(sys.argv) < 4:
            print("Usage: python3 hdfs_ops.py get <hdfs-src-path> <local-dest-path>")
            sys.exit(1)
        hdfs_src = sys.argv[2]
        local_dest = sys.argv[3]
        run_hdfs_cmd(["-get", "-f", hdfs_src, local_dest])
        print(f"File copied from HDFS: {hdfs_src} to local: {local_dest}")

    elif operation == "ls":
        if len(sys.argv) < 3:
            print("Usage: python3 hdfs_ops.py ls <hdfs-dir-path>")
            sys.exit(1)
        hdfs_dir = sys.argv[2]
        output = run_hdfs_cmd(["-ls", hdfs_dir])
        print(f"Contents of HDFS directory: {hdfs_dir}")
        print(output)

    else:
        print(f"Unknown operation: {operation}")
        print_usage_and_exit()

if __name__ == "__main__":
    main()
