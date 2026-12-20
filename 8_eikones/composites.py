# composites.py — συνθέσεις φωτογραφιών για τις εικόνες της διπλωματικής (α), (β), ...
# Χρήση: python composites.py <φάκελος φωτογραφιών 1> <φάκελος φωτογραφιών 2> <φάκελος figures_st5> [φάκελος εξόδου]
# Τα ονόματα αρχείων παρακάτω είναι αυτά που είχαν οι φωτογραφίες στους φακέλους εισόδου.
import sys, os
from PIL import Image, ImageDraw, ImageFont, ImageOps
U, M, F = (os.path.join(a, '') for a in sys.argv[1:4])
O = os.path.join(sys.argv[4] if len(sys.argv) > 4 else 'extra', ''); os.makedirs(O, exist_ok=True)
try: FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',34)
except: FONT=ImageFont.load_default()
def load(p,crop=None):
    im=ImageOps.exif_transpose(Image.open(p)).convert('RGB')
    if crop: w,h=im.size; im=im.crop((int(crop[0]*w),int(crop[1]*h),int(crop[2]*w),int(crop[3]*h)))
    return im
def grid(items,ncols,out,cellh=700,gap=16):
    ims=[load(p,c) for p,c in items]
    rows=[ims[i:i+ncols] for i in range(0,len(ims),ncols)]
    rendered=[]
    for row in rows:
        rs=[im.resize((int(im.width*cellh/im.height),cellh)) for im in row]
        rendered.append(rs)
    W=max(sum(r.width for r in rs)+gap*(len(rs)-1) for rs in rendered)
    H=cellh*len(rendered)+gap*(len(rendered)-1)
    canvas=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(canvas); k=0
    for ri,rs in enumerate(rendered):
        x=(W-(sum(r.width for r in rs)+gap*(len(rs)-1)))//2; y=ri*(cellh+gap)
        for r in rs:
            canvas.paste(r,(x,y)); lab=f'({chr(945+k)})'
            d.rectangle([x+8,y+8,x+8+70,y+8+46],fill='white'); d.text((x+14,y+12),lab,fill='black',font=FONT)
            x+=r.width+gap; k+=1
    if W>2400: canvas=canvas.resize((2400,int(H*2400/W)))
    canvas.save(O+out,quality=88); print(out,canvas.size)
# Front: evolution of capture setups
grid([(U+'77fda7b5-1770809783483.jpg',None),(U+'2b019316-1773035113430.jpg',None),(U+'c1510c6e-1773035113606.jpg',None),(M+'IMG_4640.jpeg',None)],4,'f01_setups.jpg',cellh=620)
# Front: the two bones
grid([(U+'e33b76cc-20260714_135953241_iOS.jpg',(0.1,0.25,0.9,0.85)),(U+'ec12a3cb-image.png',(0.335,0.06,0.665,0.93))],2,'f02_bones.jpg',cellh=800)
# Part A: initial session
grid([(U+'2b019316-1773035113430.jpg',None),(U+'c1510c6e-1773035113606.jpg',None),(U+'5fbe8403-1773051156092.jpg',None),(U+'544cdfca-1773053349454.jpg',None)],2,'a01_initial_session.jpg',cellh=620)
# Part C: setup top + KL1500
grid([(M+'IMG_4640.jpeg',None),(M+'IMG_4642.jpeg',None)],2,'c01_kl1500.jpg',cellh=800)
# Part C: st3 frames from rings
grid([(U+'ff588df7-20260714_141544394_iOS.jpg',None),(U+'66842b93-20260714_140615539_iOS.jpg',None),(U+'081a0773-20260714_140505673_iOS.jpg',None),(U+'277e6003-20260714_142031868_iOS.jpg',None),(U+'1f078df7-20260714_141141868_iOS.jpg',None)],5,'c02_st3_frames.jpg',cellh=900)
# Part E: merge by distance
grid([(U+'19e29fcf-image.png',None),(U+'2b4adbf1-image.png',None)],2,'e01_blender_merge.jpg',cellh=700)
# Part E: neck caliper
grid([(U+'2b4bd14b-image.jpg',None),(U+'3f3cc40b-image.jpg',None),(U+'d70ad7cf-image.jpg',None)],3,'e02_caliper_neck.jpg',cellh=900)
# Part E: v1 vs v2 maps (top rows)
grid([(F+'v1_unconverged/17_deviation_final.png',(0,0.1,0.92,0.52)),(F+'17_deviation_final.png',(0,0.1,0.92,0.52))],1,'e03_v1_v2_maps.jpg',cellh=500)
