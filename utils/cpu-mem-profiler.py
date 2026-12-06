'''
Example Usage:
 
python cpu-mem-profiler.py -p "python my-script.py -n 'myarg' "

To print memory usage in GB and interval of 0.5 seconds:
python cpu-mem-profiler.py -p "python my-script.py -n 'myarg' " -m GB -i 0.5

memory_info().rss: returns the resident set size, which is the non-swapped physical memory a process has used (in bytes).

CPU and memory are summed over the program and all its child processes.
CPU usage is a percentage of all cores (100% = every core is busy).
The profiler exits with the exit code of the program.
'''

import psutil
import subprocess
import time
import argparse
import shlex
import sys

def monitor_program(program, memory_unit='MB', interval=1):
    # Split the program string into arguments
    program_args = shlex.split(program)

    # Start the program
    process = subprocess.Popen(program_args)

    peak_cpu = 0
    peak_memory = 0
    cpu_usage_list = []
    memory_factor = 1  # Default is MB
    if memory_unit == 'GB':
        memory_factor = 1024  # Convert MB to GB

    start_time = time.time()
    try:
        while True:
            # Get process info for the program and all its child processes
            p = psutil.Process(process.pid)
            procs = [p] + p.children(recursive=True)

            # The first cpu_percent() call sets the reference point for the interval
            for proc in procs:
                try:
                    proc.cpu_percent(None)
                except psutil.NoSuchProcess:
                    pass
            time.sleep(interval)

            # Sum CPU and memory over the process tree; skip processes that exited
            cpu_total = 0
            rss_total = 0
            for proc in procs:
                try:
                    cpu_total += proc.cpu_percent(None)
                    rss_total += proc.memory_info().rss
                except psutil.NoSuchProcess:
                    pass

            # Update peak CPU and memory usage
            cpu_usage = cpu_total / psutil.cpu_count()
            memory_usage = rss_total / (1024 * 1024 * memory_factor)  # Convert to MB or GB

            cpu_usage_list.append(cpu_usage)
            
            if cpu_usage > peak_cpu:
                peak_cpu = cpu_usage

            if memory_usage > peak_memory:
                peak_memory = memory_usage

            # Check if the process has terminated
            if process.poll() is not None:
                break
    except psutil.NoSuchProcess:
        pass

    end_time = time.time()
    total_duration = end_time - start_time
    average_cpu = sum(cpu_usage_list) / len(cpu_usage_list) if cpu_usage_list else 0

    # Output the peak usage and other statistics
    print(f"\nFinished profiling: {program}")
    print(f"Profiling interval: {interval} sec")
    print(f"Total Duration: {total_duration:.2f} sec")
    print(f"Peak CPU Usage (% of all cores): {peak_cpu:.2f}%")
    print(f"Average CPU Usage (% of all cores): {average_cpu:.2f}%")
    print(f"Peak Memory Usage: {peak_memory:.2f} {memory_unit}")

    # Return the program's exit code (128 + signal number if a signal killed it)
    returncode = process.wait()
    return returncode if returncode >= 0 else 128 - returncode

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Monitor peak CPU and memory usage of a program.')
    parser.add_argument('-p', '--program', required=True, help='The program to run and monitor, including any arguments, enclosed in quotes.')
    parser.add_argument('-m', '--memory-unit', choices=['MB', 'GB'], default='MB', help='The unit for memory usage (MB or GB). Default is MB.')
    parser.add_argument('-i', '--interval', type=float, default=1, help='The interval in seconds for measuring CPU and memory usage. Default is 1 second.')

    args = parser.parse_args()

    sys.exit(monitor_program(args.program, args.memory_unit, args.interval))

