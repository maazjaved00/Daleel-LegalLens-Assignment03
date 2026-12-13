"""Bundle scientific code, actual run metrics/figures, report, without model weights or data."""
import json
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
results=ROOT/'results_complete'
status=results/'summary_status.json'
if not status.exists() or not json.loads(status.read_text(encoding='utf8')).get('full_4domain_5seed_protocol_complete'):
    raise SystemExit('Cannot create complete submission package before all 20 runs.')
pdf=ROOT/'Assignment_03_LegalLens_Final_Report.pdf'
if not pdf.exists(): raise SystemExit('Generate final report first.')
files=['README.md','requirements.txt','.gitignore','workflow.dot','workflow.png','run_full_a3.py','make_report.py','make_submission_zip.py','RUN_COMPLETE.ps1',
       'historical_a2_comparison.csv','src/project.py','src/calibration.py','src/__init__.py',
       'tests/test_calibration.py','Assignment_03_LegalLens_Final_Report.pdf']
archive=ROOT/'LegalLens_Assignment03_GitHub_Ready.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
    for name in files: z.write(ROOT/name, arcname=name)
    for f in results.rglob('*'):
        if f.is_file() and 'checkpoint' not in str(f).lower() and f.suffix.lower() in {'.json','.csv','.png'}:
            z.write(f,arcname=f.relative_to(ROOT).as_posix())
print('GitHub-ready assignment package:',archive,'MB=',round(archive.stat().st_size/1e6,2))
