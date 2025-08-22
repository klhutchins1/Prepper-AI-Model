#!/usr/bin/env python3
"""
Utility script to manage and monitor long-running Marker processes.
"""

import argparse
import logging
import psutil
import time
import signal
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def find_marker_processes():
    """Find all running Marker processes."""
    marker_processes = []
    
    for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'memory_info', 'cpu_percent']):
        try:
            # Check if it's a marker process
            if 'marker' in proc.info['name'].lower():
                marker_processes.append(proc)
            elif proc.info['cmdline'] and any('marker' in cmd.lower() for cmd in proc.info['cmdline']):
                marker_processes.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    
    return marker_processes


def monitor_processes(processes, interval=5, max_duration=None):
    """Monitor Marker processes and their resource usage."""
    start_time = time.time()
    
    print(f"Monitoring {len(processes)} Marker processes...")
    print("Press Ctrl+C to stop monitoring")
    print("-" * 80)
    
    try:
        while True:
            current_time = time.time()
            
            if max_duration and (current_time - start_time) > max_duration:
                print(f"\nMonitoring stopped after {max_duration} seconds")
                break
            
            # Check if processes are still running
            active_processes = []
            for proc in processes:
                try:
                    if proc.is_running():
                        active_processes.append(proc)
                        memory_mb = proc.memory_info().rss / 1024 / 1024
                        cpu_percent = proc.cpu_percent()
                        elapsed = current_time - proc.create_time()
                        
                        print(f"PID: {proc.pid:6d} | "
                              f"Memory: {memory_mb:6.1f}MB | "
                              f"CPU: {cpu_percent:5.1f}% | "
                              f"Elapsed: {elapsed/60:6.1f}min | "
                              f"Status: Running")
                    else:
                        print(f"PID: {proc.pid:6d} | Status: Terminated")
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    print(f"PID: {proc.pid:6d} | Status: Access Denied")
            
            processes = active_processes
            
            if not processes:
                print("No active Marker processes found")
                break
            
            print("-" * 80)
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped by user")


def kill_processes(processes, force=False):
    """Kill Marker processes."""
    killed_count = 0
    
    for proc in processes:
        try:
            if proc.is_running():
                if force:
                    logger.info(f"Force killing process {proc.pid}")
                    proc.kill()
                else:
                    logger.info(f"Terminating process {proc.pid}")
                    proc.terminate()
                
                killed_count += 1
                
                # Wait for termination
                try:
                    proc.wait(timeout=10)
                    logger.info(f"Process {proc.pid} terminated successfully")
                except psutil.TimeoutExpired:
                    logger.warning(f"Process {proc.pid} did not terminate, force killing")
                    proc.kill()
                    
        except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
            logger.warning(f"Error killing process {proc.pid}: {e}")
    
    return killed_count


def kill_process_tree(processes, force=False):
    """Kill Marker processes and their entire process tree."""
    killed_count = 0
    
    for proc in processes:
        try:
            if proc.is_running():
                logger.info(f"Killing process tree for PID {proc.pid}")
                
                # Get all children
                children = proc.children(recursive=True)
                
                # Kill children first
                for child in children:
                    try:
                        if force:
                            child.kill()
                        else:
                            child.terminate()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                
                # Kill parent
                try:
                    if force:
                        proc.kill()
                    else:
                        proc.terminate()
                        proc.wait(timeout=10)
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired):
                    try:
                        proc.kill()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                
                killed_count += 1
                
        except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
            logger.warning(f"Error killing process tree for PID {proc.pid}: {e}")
    
    return killed_count


def main():
    parser = argparse.ArgumentParser(description='Manage Marker PDF processing processes')
    parser.add_argument('--list', action='store_true', help='List all Marker processes')
    parser.add_argument('--monitor', action='store_true', help='Monitor Marker processes')
    parser.add_argument('--kill', action='store_true', help='Kill Marker processes')
    parser.add_argument('--force', action='store_true', help='Force kill processes')
    parser.add_argument('--kill-tree', action='store_true', help='Kill process trees')
    parser.add_argument('--interval', type=int, default=5, help='Monitoring interval in seconds')
    parser.add_argument('--duration', type=int, help='Maximum monitoring duration in seconds')
    parser.add_argument('--pid', type=int, help='Target specific process by PID')
    
    args = parser.parse_args()
    
    if not any([args.list, args.monitor, args.kill, args.kill_tree]):
        parser.print_help()
        return
    
    # Find Marker processes
    all_processes = find_marker_processes()
    
    if args.pid:
        # Filter by specific PID
        target_processes = [p for p in all_processes if p.pid == args.pid]
        if not target_processes:
            logger.error(f"No Marker process found with PID {args.pid}")
            return
    else:
        target_processes = all_processes
    
    if not target_processes:
        logger.info("No Marker processes found")
        return
    
    # List processes
    if args.list:
        print(f"Found {len(target_processes)} Marker process(es):")
        for proc in target_processes:
            try:
                memory_mb = proc.memory_info().rss / 1024 / 1024
                cpu_percent = proc.cpu_percent()
                elapsed = time.time() - proc.create_time()
                cmdline = ' '.join(proc.cmdline()) if proc.cmdline() else 'N/A'
                
                print(f"PID: {proc.pid:6d} | "
                      f"Memory: {memory_mb:6.1f}MB | "
                      f"CPU: {cpu_percent:5.1f}% | "
                      f"Elapsed: {elapsed/60:6.1f}min | "
                      f"Command: {cmdline[:50]}...")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                print(f"PID: {proc.pid:6d} | Status: Access Denied")
    
    # Monitor processes
    if args.monitor:
        monitor_processes(target_processes, args.interval, args.duration)
    
    # Kill processes
    if args.kill:
        killed = kill_processes(target_processes, args.force)
        logger.info(f"Killed {killed} Marker process(es)")
    
    # Kill process trees
    if args.kill_tree:
        killed = kill_process_tree(target_processes, args.force)
        logger.info(f"Killed {killed} Marker process tree(s)")


if __name__ == '__main__':
    main()











