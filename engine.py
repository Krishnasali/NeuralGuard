"""Media triage. Pixel residuals are descriptive, never authenticity scores."""
import base64
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

CONFIG = dict(name='NeuralGuard', title='Media inspection', action='Inspect media',
              description='Review recompression residuals and sample video frames for closer inspection.',
              accept='.png,.jpeg,.jpg,.mp4,.mov,.webm', query='', prompt='',
              modes=['Artifact inspection','EfficientNet classifier'])


def synthetic():
    image=Image.new('RGB',(640,360),'#31565f')
    pen=ImageDraw.Draw(image)
    for i in range(0,640,16):
        pen.line((i,0,640-i,360),fill='#3b7080',width=3)
    pen.ellipse((150,36,470,320),fill='#f5d69e')
    pen.rectangle((292,132,550,260),fill='#de6543')
    return image


def frames(files):
    if not files:
        return [synthetic()]
    name,content=files[0]
    if Path(name).suffix.lower() in ('.mp4','.mov','.webm'):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/('clip'+Path(name).suffix.lower())
            source.write_bytes(content)
            subprocess.run(['ffmpeg','-nostdin','-v','error','-protocol_whitelist','file',
                            '-f','matroska' if source.suffix=='.webm' else 'mov','-i',str(source),
                            '-an','-t','30','-vf','fps=1:round=up,scale=640:-2',
                            '-frames:v','30',str(root/'frame%03d.png')],
                           check=True,capture_output=True,timeout=40)
            images=[Image.open(p).convert('RGB') for p in sorted(root.glob('frame*.png'))]
            if not images:
                raise ValueError('No frames decoded.')
            return images
    image=Image.open(BytesIO(content),formats=['PNG','JPEG'])
    if image.width*image.height>18000000:
        raise ValueError('Choose an image under 18 megapixels.')
    return [ImageOps.exif_transpose(image).convert('RGB')]


def residual(image):
    buffer=BytesIO()
    image.save(buffer,'JPEG',quality=90)
    rgb=np.asarray(image,dtype=float)
    delta=np.abs(rgb-np.asarray(Image.open(buffer))).mean(axis=2)
    heat=np.clip(delta*12,0,255).astype('uint8')
    warm=ImageOps.colorize(Image.fromarray(heat),'#101b37','#ffb748')
    return float(delta.mean()), float(np.percentile(delta,95)),warm


def analyze(files,query,mode):
    images=frames(files)
    classifier=mode=='EfficientNet classifier'
    if classifier:
        if not Path('weights.pt').is_file():
            raise ValueError('Train a model and supply weights.pt first. See training instructions.')
        from model import scores
        probs=scores(images)
    rows, peak, preview=[], -1,None
    for i,image in enumerate(images):
        image.thumbnail((960,720))
        avg,q95,heat=residual(image)
        if q95>peak:
            peak=q95
            preview=Image.new('RGB',(image.width*2,image.height))
            preview.paste(image)
            preview.paste(heat,(image.width,0))
        rows.append([i+1,round(avg,3),round(q95,3),round(probs[i],4) if classifier else 'Unscored'])
    buffer=BytesIO()
    preview.save(buffer,'JPEG',quality=86)
    uri='data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()
    pred=f'{np.mean(probs):.1%}' if classifier else 'Off'
    return dict(heading='Source and recompression heatmap',image=uri,
                metrics={'Frames':len(rows),'Peak P95':round(peak,2),'Mean fake score':pred},
                rows=rows,columns=['Sample','Mean error','P95 error','Model score'],
                chart=[[f'Sample {r[0]} · P95',r[2]] for r in rows],
                summary='The preview shows the sample with the largest 95th-percentile residual. Warmer pixels changed more after JPEG compression.',
                note='Ordinary editing and encoding can produce these patterns. No authenticity conclusion follows from the heatmap.')
