# Example images

Image files are kept out of git. To get public sample images for the UI's "Load sample X-rays"
button:

```bash
python scripts/download_public_tb_data.py --out data --datasets montgomery
cp data/montgomery/images/MCUCXR_0001_0.png data/montgomery/images/MCUCXR_0104_1.png examples/
```

Montgomery County chest X-ray set, U.S. National Library of Medicine.
Jaeger S. et al., Quant Imaging Med Surg 2014;4(6):475-477.
