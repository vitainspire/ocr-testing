pip install requests pillow

ssh -i "path\to\handwritten.pem" -N -L 8000:127.0.0.1:8000 ec2-user@ip-address

python batch_ocr.py "path\to\10000-images-folder" --endpoint http://127.0.0.1:8000 --timeout 120 --output results.json
