"""
Process Manager — Start/stop Python scripts from the web dashboard
===================================================================
Manages Ralph and Trainer as subprocesses.
Captures stdout/stderr in memory buffers for streaming to web.
Also persists logs to files for rejoin after dashboard restart.
"""

import subprocess
import threading
import time
import os
from datetime import datetime
from collections import deque

PYTHON = r"C:\Users\donmi\AppData\Local\Programs\Python\Python312\python.exe"
PROJECT_DIR = r"C:\claude"
LOG_DIR = r"C:\claude\logs"
os.makedirs(LOG_DIR, exist_ok=True)

# In-memory log buffers (deque = fixed size, old lines dropped)
_processes = {}  # name -> {'proc': Popen, 'logs': deque, 'status': str, 'started': str}
_lock = threading.Lock()


def _stream_output(name, proc):
    """Read process stdout line by line and store in memory buffer + log file"""
    log_file = os.path.join(LOG_DIR, f"{name}.log")
    try:
        with open(log_file, 'a', encoding='utf-8') as f:
            for line in iter(proc.stdout.readline, ''):
                if not line:
                    break
                line = line.rstrip('\n\r')
                with _lock:
                    if name in _processes:
                        _processes[name]['logs'].append(line)
                f.write(line + '\n')
                f.flush()
            proc.wait()
            with _lock:
                if name in _processes:
                    _processes[name]['status'] = f"stopped (exit {proc.returncode})"
                    _processes[name]['logs'].append(f"[PROCESS] Exited with code {proc.returncode}")
                    f.write(f"[PROCESS] Exited with code {proc.returncode}\n")
    except:
        with _lock:
            if name in _processes:
                _processes[name]['status'] = 'crashed'


def start_process(name, script, args=''):
    """Start a Python script as a subprocess"""
    with _lock:
        # Kill existing if running
        if name in _processes and _processes[name]['proc'].poll() is None:
            _processes[name]['proc'].kill()
            time.sleep(0.5)

    # Clear old log file for fresh start
    log_file = os.path.join(LOG_DIR, f"{name}.log")
    try:
        with open(log_file, 'w') as f:
            f.write(f"[PROCESS] Starting {script} {args} at {datetime.utcnow().isoformat()}\n")
    except:
        pass

    cmd = [PYTHON, os.path.join(PROJECT_DIR, script)]
    if args:
        cmd.extend(args.split(',') if ',' not in args else [args])

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, cwd=PROJECT_DIR
    )

    with _lock:
        _processes[name] = {
            'proc': proc,
            'logs': deque(maxlen=5000),  # keep last 5000 lines in memory
            'status': 'running',
            'started': datetime.utcnow().isoformat(),
            'script': script,
            'args': args,
            'pid': proc.pid,
        }

    # Start output reader thread
    t = threading.Thread(target=_stream_output, args=(name, proc), daemon=True)
    t.start()

    return proc.pid


def stop_process(name):
    """Stop a running process"""
    with _lock:
        if name in _processes:
            proc = _processes[name]['proc']
            if proc.poll() is None:
                proc.kill()
                _processes[name]['status'] = 'stopped (killed)'
                _processes[name]['logs'].append("[PROCESS] Killed by user")
                return True
    return False


def get_process_status(name):
    """Get status of a process"""
    with _lock:
        if name not in _processes:
            return {'status': 'not_started', 'pid': None}
        p = _processes[name]
        is_running = p['proc'].poll() is None
        return {
            'status': 'running' if is_running else p['status'],
            'pid': p['pid'],
            'started': p['started'],
            'script': p['script'],
            'args': p['args'],
            'log_count': len(p['logs']),
        }


def get_process_logs(name, offset=0):
    """Get log lines since offset (for streaming). Falls back to log file."""
    with _lock:
        if name in _processes:
            logs = list(_processes[name]['logs'])
        else:
            logs = None

    # If no in-memory logs, try loading from file
    if logs is None or len(logs) == 0:
        log_file = os.path.join(LOG_DIR, f"{name}.log")
        if os.path.exists(log_file):
            try:
                with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                    logs = [l.rstrip('\n\r') for l in f.readlines()]
            except:
                logs = []
        else:
            return [], 0

    # offset = number of lines already sent
    if offset >= len(logs):
        return [], len(logs)

    new_lines = logs[offset:]
    return new_lines, len(logs)


def is_running(name):
    with _lock:
        if name not in _processes:
            return False
        return _processes[name]['proc'].poll() is None


def get_all_status():
    """Get status of all managed processes"""
    result = {}
    with _lock:
        for name, p in _processes.items():
            is_run = p['proc'].poll() is None
            result[name] = {
                'status': 'running' if is_run else p['status'],
                'pid': p['pid'],
                'started': p['started'],
            }
    return result
