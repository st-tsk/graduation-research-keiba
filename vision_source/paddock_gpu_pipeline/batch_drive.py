"""Read existing private Google Drive videos one at a time; CPU extraction.
Install alongside run_pipeline.py + paddock_labels_01.csv.
No Drive writes. No Gemini requests. No bulk original video downloads.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
FOLDER_ID = os.environ.get('PADDOCK_DRIVE_FOLDER_ID', '')
DEFAULT_URL = 'https://drive.google.com/drive/folders/' + FOLDER_ID
SCOPE = 'https://www.googleapis.com/auth/drive.readonly'
DEFAULT_TOKEN = Path.home() / '.config' / 'paddock-cpu' / 'drive-token.json'
FOLDER_MIME = 'application/vnd.google-apps.folder'

def folder_id(value):
    u = urlparse(value)
    m = re.fullmatch(r'/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]+)', u.path.rstrip('/'))
    if u.scheme != 'https' or u.netloc != 'drive.google.com' or not m:
        raise ValueError('Google Driveのフォルダ共有URLを指定してください。')
    if m.group(1) != FOLDER_ID:
        raise ValueError('この配布版の動画対応表は指定済みpadokkuフォルダ専用です。別フォルダには使用できません。')
    return m.group(1)

def read_manifest(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows:
        raise ValueError('対応表が空です')
    ids=set();keys=set()
    for row in rows:
        k=(row['race_id'],row['horse_id'])
        if not all(re.fullmatch(r'\d+',x) for x in k):
            raise ValueError('不正なレースID/馬ID')
        ident=row['drive_file_id']
        name=row['original_filename']
        if not re.fullmatch(r'[A-Za-z0-9_-]+',ident) or Path(name).name!=name or not name.lower().endswith('.mp4') or int(row['size_bytes'])<=0:
            raise ValueError('不正な動画対応表')
        if k in keys or ident in ids:raise ValueError('重複した動画IDまたは出走馬ID')
        ids.add(ident);keys.add(k)
    return rows

def write_private_token(path, text):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.drive-token-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            f.write(text);f.flush();os.fsync(f.fileno())
        os.chmod(tmp,0o600)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def authenticate(credentials_path, token_path):
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    creds=None
    if token_path.exists():
        with token_path.open(encoding='utf-8') as f:
            saved=json.load(f)
        if set(saved.get('scopes') or [])!={SCOPE}:
            raise RuntimeError('既存トークンの権限が異なります。別の --token パスを指定してください。')
        creds=Credentials.from_authorized_user_info(saved,[SCOPE])
        if not creds.valid and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as exc:
                # Never display exception bodies which may contain credential details.
                raise RuntimeError('認証の更新に失敗しました。別の --token パスで再認証してください。') from None
    if creds is None or not creds.valid:
        if not credentials_path.is_file():
            raise FileNotFoundError('Desktop app用OAuth credentials.jsonが必要です。README_Drive.mdを参照してください。')
        client=json.loads(credentials_path.read_text(encoding='utf-8'))
        if 'installed' not in client:raise ValueError('Desktop app型のOAuth認証ファイルを指定してください。')
        flow=InstalledAppFlow.from_client_secrets_file(str(credentials_path),scopes=[SCOPE])
        creds=flow.run_local_server(port=0,authorization_prompt_message='ブラウザでGoogle Driveの読み取り専用認証を行ってください。',success_message='認証が完了しました。ターミナルに戻ってください。',open_browser=True)
    if set(getattr(creds, "granted_scopes", None) or creds.scopes or [])!={SCOPE}:
        raise RuntimeError('要求した読み取り専用権限と認証結果が一致しません。')
    write_private_token(token_path,creds.to_json())
    return build('drive','v3',credentials=creds,cache_discovery=False)

def metadata(service, ident):
    return service.files().get(fileId=ident,fields='id,name,mimeType,size,md5Checksum,parents,trashed,capabilities(canDownload)',supportsAllDrives=True).execute(num_retries=3)

def race_folders(service, root_id):
    root=metadata(service,root_id)
    if root.get('mimeType')!=FOLDER_MIME or root.get('trashed'):
        raise RuntimeError('共有リンクは有効なフォルダではありません。')
    ids={};page=None
    while True:
        resp=service.files().list(q=f"'{root_id}' in parents and trashed = false and mimeType = '{FOLDER_MIME}'",fields='nextPageToken,files(id,name)',pageSize=1000,pageToken=page,supportsAllDrives=True,includeItemsFromAllDrives=True).execute(num_retries=3)
        for item in resp.get('files',[]):
            ids[item['id']]=item['name']
        page=resp.get('nextPageToken')
        if not page:break
    if not ids:raise RuntimeError('padokku内のレースフォルダが見つかりません。')
    return ids

def check_video(row, info, folders):
    if (info.get('id')!=row['drive_file_id'] or info.get('name')!=row['original_filename'] or info.get('trashed')
        or int(info.get('size',-1))!=int(row['size_bytes'])
        or info.get('mimeType')!='video/mp4'
        or info.get('capabilities',{}).get('canDownload') is False):
        raise RuntimeError('動画の名前/容量/形式/ダウンロード権限が対応表と一致しません。')
    if not any(folders.get(parent)==row['race_folder'] for parent in info.get('parents',[])):
        raise RuntimeError('動画が指定のpadokkuレースフォルダ内にありません。')

def download(service, row, info, target):
    from googleapiclient.http import MediaIoBaseDownload
    with target.open('wb') as f:
        req=service.files().get_media(fileId=row['drive_file_id'],supportsAllDrives=True)
        dl=MediaIoBaseDownload(f,req,chunksize=1024*1024)
        done=False
        while not done:
            status,done=dl.next_chunk(num_retries=3)
            if f.tell()>int(row['size_bytes']):raise RuntimeError('動画容量が予定を超えました。')
    if target.stat().st_size!=int(row['size_bytes']):raise RuntimeError('取得した動画の容量が一致しません。')
    with target.open('rb') as f: digest=hashlib.file_digest(f,'md5').hexdigest()
    if info.get('md5Checksum') and info['md5Checksum']!=digest:
        raise RuntimeError('動画のMD5が一致しません。')
    return digest

def finished(out):
    if not (out/'status.json').is_file():return False
    s=json.loads((out/'status.json').read_text())
    paths=['Gplus_markers.mp4','Gplus_coordinates.npz','metrics.json','source.json']
    if s.get('skeleton')!='done':return False
    if s.get('contour')=='candidate_requires_review':
        paths+=['phase/selected/mask.png','phase/selected/outline.png','luminance/local_relative_luminance.npy','luminance/local_relative_luminance.png','marker_schema.json']
        if s.get('luminance')!='done_same_frame':return False
    elif s.get('contour')!='no_valid_event':return False
    return all((out/p).is_file() and (out/p).stat().st_size>0 for p in paths)

# Only remove known redundant outputs from this invocation, after validation.
# Keep selected original, selected marker annotations, mask, outline, 3 modalities,
# complete coordinates, logs, phase candidate metadata, and still comparison.
COMPACT_FILES=('G.npz','G.mp4','phase_cache.npz','original_Gplus_comparison.mp4',
 'luminance/individual_scales.npz','luminance/scale_1.png','luminance/scale_2.png','luminance/scale_3.png',
 'phase/selected/transparent.png','phase/selected/overlay.png')
CANDIDATE_IMAGES=('original.png','mask.png','outline.png','transparent.png','overlay.png','phase_markers.png','normalized_mask.png','normalized_outline.png','guide.png')
def compact(out):
    removed=0
    files=[out/name for name in COMPACT_FILES]
    candidate_root=out/'phase/candidates'
    if candidate_root.is_dir():
        for child in candidate_root.iterdir():
            if child.is_dir() and not child.is_symlink():
                files.extend(child/name for name in CANDIDATE_IMAGES)
    for f in files:
        if f.is_file() and not f.is_symlink():
            removed+=f.stat().st_size;f.unlink()
    return removed

def run_batch(args, service, rows, folders, fetch=download, runner=subprocess.run):
    base=args.out.resolve();base.mkdir(parents=True,exist_ok=True)
    if not (ROOT/'run_pipeline.py').is_file():raise FileNotFoundError('既存CPU版と同じフォルダにbatch_drive.pyを配置してください。')
    attempted=completed=errors=0
    with (base/'drive_progress.jsonl').open('a',encoding='utf-8') as log:
        def record(row,status,**extra):
            result={'race_id':row['race_id'],'horse_id':row['horse_id'],'status':status,**extra}
            text=json.dumps(result,ensure_ascii=False);log.write(text+'\n');log.flush();print(text,flush=True)
        for row in rows:
            out=base/row['race_id']/row['horse_id']
            if finished(out):
                source_info=json.loads((out/'source.json').read_text())
                if source_info.get('inference_device')!=os.environ.get('PADDOCK_DEVICE','cuda'):
                    record(row,'inference_device_mismatch_use_new_output');errors+=1
                    if not args.continue_on_error:break
                    continue
                meta_path=out/'drive_source.json'
                old=json.loads(meta_path.read_text()) if meta_path.exists() else {}
                if old.get('drive_file_id')==row['drive_file_id']:
                    # Check remote version without downloading the original.
                    try:
                        info=metadata(service,row['drive_file_id']);check_video(row,info,folders)
                    except Exception as e:
                        record(row,'source_check_failed',error=type(e).__name__);errors+=1
                        if not args.continue_on_error:break
                        continue
                    if info.get('md5Checksum') and old.get('md5')==info['md5Checksum']:
                        record(row,'already_processed');completed+=1;continue
                    record(row,'source_changed_or_checksum_unavailable');errors+=1
                    if not args.continue_on_error:break
                    continue
            if args.limit is not None and attempted>=args.limit:break
            if out.exists() and any(out.iterdir()):
                record(row,'existing_or_partial_output_review_required');errors+=1
                if not args.continue_on_error:break
                continue
            attempted+=1;t=time.monotonic()
            try:
                # Default compact needs some transient output space as well as original.
                if shutil.disk_usage(base).free < max(512*1024**2, int(row['size_bytes'])*4):
                    raise RuntimeError('空き容量が512MB未満です。保存先を変更してください。')
                info=metadata(service,row['drive_file_id']);check_video(row,info,folders)
                record(row,'downloading',bytes=int(row['size_bytes']))
                # The original MP4 exists only in this dedicated temporary directory.
                with tempfile.TemporaryDirectory(prefix='paddock-video-',dir=base) as td:
                    src=Path(td)/row['original_filename']
                    md5=fetch(service,row,info,src)
                    record(row,'processing_'+os.environ.get('PADDOCK_DEVICE','cuda'))
                    exitcode=runner([sys.executable,str(ROOT/'run_pipeline.py'),'--input',str(src),'--out',str(out),'--threads',str(args.threads)]).returncode
                    if exitcode!=0 or not finished(out):raise RuntimeError('動画処理が未完了です。出力ログを確認してください。')
                    # Store provenance only for a completed inspected set of outputs.
                    (out/'drive_source.json').write_text(json.dumps({'drive_file_id':row['drive_file_id'],'name':row['original_filename'],'bytes':int(row['size_bytes']),'md5':md5},ensure_ascii=False,indent=2),encoding='utf-8')
                    removed=0 if args.keep_review else compact(out)
                # TemporaryDirectory has removed the downloaded source even on ordinary errors.
                state=json.loads((out/'status.json').read_text())
                completed+=1
                record(row,'processed',contour=state['contour'],temp_source_removed=True,removed_redundant_bytes=removed,elapsed_sec=round(time.monotonic()-t,2))
            except KeyboardInterrupt:
                record(row,'interrupted');raise
            except Exception as e:
                # HttpError may include private request metadata; no raw response or tokens.
                record(row,'failed',error=str(e) if isinstance(e,(RuntimeError,ValueError)) else type(e).__name__)
                errors+=1
                if not args.continue_on_error:break
    print(json.dumps({'manifest_rows':len(rows),'completed_or_skipped':completed,'attempted':attempted,'errors':errors},ensure_ascii=False))
    return 1 if errors else 0

def main():
    p=argparse.ArgumentParser(description='Google Driveの動画を1本ずつCPU処理')
    p.add_argument('--folder-url',default=DEFAULT_URL,help='padokku folder link')
    p.add_argument('--credentials',type=Path,default=ROOT/'credentials.json')
    p.add_argument('--token',type=Path,default=DEFAULT_TOKEN)
    p.add_argument('--manifest',type=Path,default=ROOT/'paddock_labels_235.csv')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--limit',type=int,help='Maximum new attempts; skip completed unchanged outputs')
    p.add_argument('--keep-review',action='store_true',help='Keep full comparison videos and redundant intermediates')
    p.add_argument('--continue-on-error',action='store_true')
    p.add_argument('--dry-run',action='store_true',help='Validate local manifest/link only. No OAuth or downloads.')
    args=p.parse_args()
    if args.threads<1 or args.limit is not None and args.limit<1:p.error('positive threads/limit required')
    ident=folder_id(args.folder_url);rows=read_manifest(args.manifest)
    print(f'{len(rows)} videos, total {sum(int(r["size_bytes"]) for r in rows)/1e9:.2f} GB, largest {max(int(r["size_bytes"]) for r in rows)/1e6:.2f} MB')
    if args.dry_run:print('URL/manifest validated; no Google API connection or download.');return
    service=authenticate(args.credentials.expanduser(),args.token.expanduser())
    folders=race_folders(service,ident)
    raise SystemExit(run_batch(args,service,rows,folders))

if __name__=='__main__':main()
