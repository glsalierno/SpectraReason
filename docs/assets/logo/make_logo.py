import numpy as np, math, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams['svg.fonttype']='path'
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Polygon, FancyBboxPatch
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
FP=FontProperties(family='Lato', weight='bold')  # Lato, SIL Open Font License
x=np.linspace(-1,1,800); s=0.19
g=np.exp(-x**2/(2*s*s)); d1=-x/s**2*g; d1/=abs(d1).max(); d2=(x**2/s**4-1/s**2)*g; d2/=abs(d2).max()
def hexagon(ax,cx,cy,r,col,lw):
    pts=[(cx+r*math.cos(math.radians(a)), cy+r*math.sin(math.radians(a))) for a in (90,30,-30,-90,-150,150)]
    ax.add_patch(Polygon(pts,closed=True,fill=False,ec=col,lw=lw,joinstyle='miter'))
def grad_line(ax,X,Y,c1,c2,lw):
    pts=np.array([X,Y]).T.reshape(-1,1,2); segs=np.concatenate([pts[:-1],pts[1:]],axis=1)
    cm=LinearSegmentedColormap.from_list('g',[c2,c1]); t=(Y[:-1]-Y.min())/(Y.max()-Y.min())
    ax.add_collection(LineCollection(segs,colors=cm(t),lw=lw,capstyle='round',joinstyle='round'))
def draw(ax,cx,cy,r,ring,cols,lw_ring,lw_c,dark=False):
    hexagon(ax,cx,cy,r,ring,lw_ring)
    half=r*0.866; base=cy-0.08*r; amp=0.62*r; X=cx+x*half
    ax.plot([cx-half,cx+half],[base,base],color=cols[3],lw=lw_c*0.8,solid_capstyle='butt')
    ax.plot(X,base+0.55*amp*d2,color=cols[2],lw=lw_c,solid_capstyle='round')
    ax.plot(X,base-0.40*amp*d1,color=cols[1],lw=lw_c,solid_capstyle='round')
    if dark: grad_line(ax,X,base+amp*g,'#FF6A00','#FFC107',lw_c)
    else: ax.plot(X,base+amp*g,color=cols[0],lw=lw_c,solid_capstyle='round')
def fig(w,h):
    f=plt.figure(figsize=(w,h),dpi=100); ax=f.add_axes([0,0,1,1]); ax.set_xlim(0,w*100); ax.set_ylim(0,h*100); ax.axis('off'); ax.set_aspect('equal'); return f,ax
LC=['#D55E00','#E69F00','#009E73','#009E73']
f,ax=fig(5.12,5.12); draw(ax,256,300,185,'#0072B2',LC,9,6)
ax.text(256,58,'SpectraReason',ha='center',va='center',fontproperties=FP,fontsize=46,color='#0072B2')
f.savefig('logo_light.svg',transparent=True); f.savefig('logo_light.png',transparent=True,dpi=200); plt.close(f)
f,ax=fig(12,3); draw(ax,150,150,125,'#0072B2',LC,7,4.5)
ax.text(300,150,'SpectraReason',ha='left',va='center',fontproperties=FP,fontsize=78,color='#0072B2')
f.savefig('logo_horizontal.svg',transparent=True); f.savefig('logo_horizontal.png',transparent=True,dpi=200); plt.close(f)
f,ax=fig(5.12,5.12)
ax.add_patch(FancyBboxPatch((12,12),488,488,boxstyle='round,pad=0,rounding_size=96',fc='#0B1F3A',ec='none'))
draw(ax,256,256,200,'#FFFFFF',['#FF6A00','#00E5FF','#2EE88A','#00E5FF'],11,7,dark=True)
f.savefig('icon_dark.svg',transparent=True); f.savefig('icon_dark.png',transparent=True,dpi=200); plt.close(f)
from PIL import Image
im=Image.open('icon_dark.png'); [im.resize((s,s),Image.LANCZOS).save(f'icon_dark_{s}.png') for s in (32,64,180,512)]
im.resize((256,256),Image.LANCZOS).save('favicon.ico',sizes=[(16,16),(32,32),(48,48),(64,64)])
a=Image.open('logo_light.png').convert('RGBA').resize((512,512)); b=im.convert('RGBA').resize((512,512)); c=Image.open('icon_dark_32.png').convert('RGBA')
h=Image.open('logo_horizontal.png').convert('RGBA').resize((1064,266))
W=Image.new('RGBA',(1104,860),'#FFFFFF'); W.paste(a,(20,20),a); W.paste(b,(572,20),b); W.paste(c,(1060,40),c); W.paste(h,(20,570),h); W.save('preview.png')
