"""Screenshot + target -> unmodified greedy model text."""
import contextlib,sys,base64,io,time,json
from PIL import Image
def main(out):
    from vision import Frames,load,predict
    frames=Frames()
    model=load(sys.argv[1])
    print('READY',file=out,flush=True)
    for line in sys.stdin:
        d=json.loads(line)
        assert set(d)=={'png','ml'}
        im=Image.open(io.BytesIO(base64.b64decode(d['png']))).convert('RGB')
        t=time.perf_counter()
        raw=predict(model,frames,im,d['ml'])
        print(json.dumps(dict(raw=raw,seconds=time.perf_counter()-t)),file=out,flush=True)
if __name__=='__main__':
    out=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):main(out)
