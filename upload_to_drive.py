# upload_to_drive.py
"""
Script để upload project lên Google Drive
Sử dụng PyDrive để tự động upload toàn bộ project
"""

try:
    from pydrive.auth import GoogleAuth
    from pydrive.drive import GoogleDrive
except ImportError:
    print("Installing PyDrive...")
    import subprocess
    subprocess.check_call(["pip", "install", "PyDrive"])
    from pydrive.auth import GoogleAuth
    from pydrive.drive import GoogleDrive

import os
import sys


def authenticate_drive():
    """Xác thực với Google Drive"""
    gauth = GoogleAuth()
    
    # Thử load credentials đã lưu
    gauth.LoadCredentialsFile("credentials.json")
    
    if gauth.credentials is None:
        # Authenticate nếu chưa có credentials
        gauth.LocalWebserverAuth()
    elif gauth.access_token_expired:
        # Refresh nếu credentials hết hạn
        gauth.Refresh()
    else:
        # Initialize credentials
        gauth.Authorize()
    
    # Lưu credentials cho lần sau
    gauth.SaveCredentialsFile("credentials.json")
    
    drive = GoogleDrive(gauth)
    return drive


def create_drive_folder(drive, folder_name, parent_id=None):
    """Tạo folder trên Google Drive"""
    metadata = {
        'title': folder_name,
        'mimeType': 'application/vnd.google-apps.folder'
    }
    
    if parent_id:
        metadata['parents'] = [{'id': parent_id}]
    
    folder = drive.CreateFile(metadata)
    folder.Upload()
    print(f"✅ Created folder: {folder_name}")
    return folder['id']


def upload_file(drive, file_path, parent_id=None):
    """Upload file lên Google Drive"""
    file_name = os.path.basename(file_path)
    
    metadata = {'title': file_name}
    if parent_id:
        metadata['parents'] = [{'id': parent_id}]
    
    file = drive.CreateFile(metadata)
    file.SetContentFile(file_path)
    file.Upload()
    print(f"  ✅ Uploaded: {file_name}")


def upload_directory(drive, local_path, parent_id=None, exclude_dirs=None):
    """Upload toàn bộ directory lên Google Drive"""
    if exclude_dirs is None:
        exclude_dirs = ['__pycache__', '.git', '.vscode', 'logs', 'model', 'artifact_logs']
    
    items = os.listdir(local_path)
    
    for item in items:
        item_path = os.path.join(local_path, item)
        
        if os.path.isfile(item_path):
            # Upload file
            upload_file(drive, item_path, parent_id)
        elif os.path.isdir(item_path):
            # Bỏ qua thư mục trong exclude list
            if item in exclude_dirs:
                print(f"  ⏭️ Skipping: {item}")
                continue
            
            # Tạo folder trên Drive và upload nội dung
            print(f"📁 Processing folder: {item}")
            folder_id = create_drive_folder(drive, item, parent_id)
            upload_directory(drive, item_path, folder_id, exclude_dirs)


def main():
    """Main function"""
    print("🚀 Google Drive Upload Script")
    print("=" * 80)
    
    # Authenticate
    print("\n1️⃣ Authenticating with Google Drive...")
    try:
        drive = authenticate_drive()
        print("✅ Authentication successful!")
    except Exception as e:
        print(f"❌ Authentication failed: {e}")
        sys.exit(1)
    
    # Tạo folder gốc
    print("\n2️⃣ Creating project folder on Google Drive...")
    project_folder_name = "DeepFake-Detection"
    
    try:
        project_folder_id = create_drive_folder(drive, project_folder_name)
    except Exception as e:
        print(f"❌ Failed to create project folder: {e}")
        sys.exit(1)
    
    # Upload files và folders
    print(f"\n3️⃣ Uploading project files...")
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    try:
        upload_directory(drive, current_dir, project_folder_id)
        print("\n✅ Upload completed successfully!")
    except Exception as e:
        print(f"\n❌ Upload failed: {e}")
        sys.exit(1)
    
    print("\n" + "=" * 80)
    print("🎉 Project đã được upload lên Google Drive!")
    print(f"📂 Folder: {project_folder_name}")
    print("\nBạn có thể mở Colab và chạy notebook train_colab.ipynb")
    print("=" * 80)


if __name__ == "__main__":
    main()
