"""Only the PNG and requested capacity cross the inference boundary."""
import contextlib,sys,json,time,io,base64
def main(out):
    from policy import Encoder,Actor,Image
    model=Actor(Encoder())
    model.restore(sys.argv[1])
    print("READY",file=out,flush=True)
    for line in sys.stdin:
        data=json.loads(line)
        assert set(data)=={'png','ml'} and data['ml'] in (350,500)
        im=Image.open(io.BytesIO(base64.b64decode(data['png']))).convert('RGB')
        start=time.perf_counter()
        pt,prob=model.predict(im,data['ml'])
        xy=dict(x=round(pt[0]*1000/719),y=round(pt[1]*1000/1279))
        print(json.dumps(dict(raw=json.dumps(xy),grid_pixel=pt,probability=prob,seconds=time.perf_counter()-start)),file=out,flush=True)
if __name__=='__main__':
    out=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):main(out)
