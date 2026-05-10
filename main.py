#!/usr/bin/env python3
"""
main.py - Menjalankan dan menghentikan semua komponen pipeline OTOMATIS
"""

import subprocess
import os
import sys
import time
import signal
import atexit

# Global variable untuk menyimpan proses
processes = []

def cleanup():
    """Membersihkan semua proses saat exit - INI YANG AKTIF MENUTUP WINDOW"""
    print("\n\nMenghentikan semua proses...")
    
    if sys.platform == 'win32':
        # Force kill semua window pipeline berdasarkan title
        subprocess.run('taskkill /F /FI "WINDOWTITLE eq MQTT Subscriber*" /T', shell=True, capture_output=True)
        subprocess.run('taskkill /F /FI "WINDOWTITLE eq MQTT Publisher*" /T', shell=True, capture_output=True)
        subprocess.run('taskkill /F /FI "WINDOWTITLE eq Pipeline Service*" /T', shell=True, capture_output=True)
        subprocess.run('taskkill /F /FI "WINDOWTITLE eq API Server*" /T', shell=True, capture_output=True)
        
        # Juga hentikan semua python.exe yang terkait
        subprocess.run('taskkill /F /IM python.exe', shell=True, capture_output=True)
        
        print("Semua window pipeline DITUTUP")
    else:
        for proc in processes:
            proc.terminate()
            print(f"  • Menghentikan PID: {proc.pid}")
    
    print("Terima kasih telah menggunakan AIoT SECOM Pipeline!")
    sys.exit(0)

def signal_handler(sig, frame):
    """Handler untuk Ctrl+C"""
    print("\n\nPerintah stop diterima...")
    cleanup()

def main():
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    print("\n" + "="*60)
    print("AIoT SECOM Pipeline - Launcher")
    print("="*60)
    print(f"Project: {project_root}\n")
    
    # Register cleanup on exit
    atexit.register(cleanup)
    signal.signal(signal.SIGINT, signal_handler)
    
    scripts = [
        ("mqtt/subscriber.py", "MQTT Subscriber"),
        ("mqtt/publisher.py", "MQTT Publisher"),
        ("services/pipeline.py", "Pipeline Service"),
        ("api/main.py", "API Server")
    ]
    
    for i, (script_path, name) in enumerate(scripts, 1):
        full_path = os.path.join(project_root, script_path)
        
        if not os.path.exists(full_path):
            print(f"{name}: file tidak ditemukan")
            continue
        
        print(f"[{i}/4] Menjalankan {name}...")
        
        if sys.platform == 'win32':
            subprocess.Popen(
                f'start "{name}" cmd /k "cd /d "{project_root}" && python "{full_path}""',
                shell=True
            )
        else:
            proc = subprocess.Popen([sys.executable, full_path], cwd=project_root)
            processes.append(proc)
        
        time.sleep(1.5)
    
    print("\n" + "="*60)
    print("SEMUA KOMPONEN BERJALAN!")
    print("="*60)
    print("\nAPI Documentation: http://localhost:8000/docs")
    print("\nTEKAN Ctrl+C ATAU TEKAN ENTER UNTUK STOP SEMUA")
    print("   (Semua window akan otomatis tertutup)")
    print("="*60)
    
    # Keep script running sampai user stop
    try:
        input()  # Tunggu user tekan Enter
        cleanup()  # Jika Enter ditekan, langsung cleanup
    except KeyboardInterrupt:
        cleanup()  # Jika Ctrl+C ditekan, cleanup juga

if __name__ == "__main__":
    main()