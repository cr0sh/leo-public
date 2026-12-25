"""usage: extract_vision_weights.py SNAPSHOT_DIR OUT.safetensors
Copies the vision, aligner, image_* and *.ffn.gate.bias_vl tensors byte for byte (stdlib only; no torch)."""
import json,struct,sys,re
snap,out=sys.argv[1:3]
idx=json.load(open(snap+'/model.safetensors.index.json'))['weight_map']
keep=[k for k in idx if re.match(r'(vision\.|aligner\.|image_(start|end|newline)$)',k) or k.endswith('ffn.gate.bias_vl')]
by={}
for k in keep: by.setdefault(idx[k],[]).append(k)
meta={};blobs=[];off=0
for f,ks in by.items():
    fh=open(snap+'/'+f,'rb');n=struct.unpack('<Q',fh.read(8))[0];h=json.loads(fh.read(n));base=8+n
    for k in ks:
        a,b=h[k]['data_offsets'];fh.seek(base+a);data=fh.read(b-a)
        meta[k]=dict(dtype=h[k]['dtype'],shape=h[k]['shape'],data_offsets=[off,off+len(data)]);off+=len(data);blobs.append(data)
hd=json.dumps(meta).encode();hd+=b' '*(-len(hd)%8)
with open(out,'wb') as o:
    o.write(struct.pack('<Q',len(hd)));o.write(hd)
    for b in blobs:o.write(b)
print(len(keep),off)
