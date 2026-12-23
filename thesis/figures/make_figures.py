import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, sys
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],'mathtext.fontset':'stix','font.size':12})
F='E:/thesis/thesis/figures/'; B='#e6edf7'; E='#2f5079'; O='#f3c08a'
def ax(w,h,xl,yl):
    f,a=plt.subplots(figsize=(w,h)); a.set_xlim(0,xl); a.set_ylim(0,yl); a.axis('off'); return f,a
def save(f,n): f.savefig(F+n,dpi=200,bbox_inches='tight'); plt.close(f)
def box(a,x,y,w,h,s,fc=B,fs=12): a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.08',fc=fc,ec=E,lw=1.4)); a.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=fs)
def arr(a,p,q): a.annotate('',q,p,arrowprops=dict(arrowstyle='-|>',color=E,lw=1.5))
def grid(a,x,y,M,c=.6,col=None,fs=11):
    M=np.array(M); n,m=M.shape
    for i in range(n):
        for j in range(m):
            a.add_patch(Rectangle((x+j*c,y+(n-1-i)*c),c,c,fc=col(i,j) if col else 'white',ec=E,lw=1)); a.text(x+(j+.5)*c,y+(n-.5-i)*c,str(M[i,j]),ha='center',va='center',fontsize=fs)
def net(a,xs,ns,h,skip=(),r=.13):
    P=[[(x,h/2+(k-(n-1)/2)*.55) for k in range(n)] for x,n in zip(xs,ns)]
    for l in range(len(P)-1):
        for i,p in enumerate(P[l]):
            for j,q in enumerate(P[l+1]):
                if (l,i) not in skip and (l+1,j) not in skip: a.plot([p[0],q[0]],[p[1],q[1]],c='gray',lw=.7,zorder=1)
    for l,L in enumerate(P):
        for i,p in enumerate(L):
            d=(l,i) in skip; a.add_patch(Circle(p,r,fc='white' if d else B,ec='gray' if d else E,lw=1.3,ls='--' if d else '-',zorder=2))
            if d: a.text(*p,'x',ha='center',va='center',zorder=3,fontsize=11,color='gray')
# pipeline
f,a=ax(8,3,9.6,3.7); T=['B-mode image\n(raw screenshot)','Image\npre-processing','Image\naugmentation'];U=['Transfer learning\n(ResNet-50,\nBiomedCLIP)','Patient-level\ntesting and\nevaluation','Steatosis grade\nand Grad-CAM']
for k,s in enumerate(T): box(a,.1+3.3*k,2.3,2.6,1.2,s)
for k,s in enumerate(U): box(a,.1+3.3*(2-k),.2,2.6,1.2,s)
arr(a,(2.72,2.9),(3.38,2.9));arr(a,(6.02,2.9),(6.68,2.9));arr(a,(8,2.28),(8,1.42));arr(a,(6.68,.8),(6.02,.8));arr(a,(3.38,.8),(2.72,.8)); save(f,'pipeline.png')
# preprocessing flow
f,a=ax(8,2.8,9.6,3.4); T=['Liver image\nselection','Remove patient\ninformation','Remove calipers\nand labels'];U=['Split dual\nviews','Crop to scan\nsector','Resize and\nnormalize']
for k,s in enumerate(T): box(a,.1+3.3*k,2.1,2.6,1,s)
for k,s in enumerate(U): box(a,.1+3.3*(2-k),.2,2.6,1,s)
arr(a,(2.72,2.6),(3.38,2.6));arr(a,(6.02,2.6),(6.68,2.6));arr(a,(8,2.08),(8,1.22));arr(a,(6.68,.7),(6.02,.7));arr(a,(3.38,.7),(2.72,.7)); save(f,'prep_steps.png')
# CNN
f,a=ax(8,2.9,11,3.9)
def stack(x,y,s,n,lab):
    for k in range(n): a.add_patch(Rectangle((x+.14*k,y-.14*k),s,s,fc=B,ec=E,lw=1.1))
    a.text(x+s/2+.07*n,3.65,lab,ha='center',va='center',fontsize=11)
a.add_patch(Rectangle((.1,1.4),1.5,1.5,fc='#dddddd',ec=E)); a.text(.85,3.65,'Input image',ha='center',va='center',fontsize=11)
stack(2.3,1.7,1.3,4,'Convolution'); stack(4.7,1.95,.8,4,'Pooling'); stack(6.5,2.0,.6,6,'Convolution\nand pooling')
arr(a,(1.65,2.1),(2.25,2.1));arr(a,(4.1,2.1),(4.65,2.1));arr(a,(5.98,2.1),(6.45,2.1));arr(a,(7.85,2.1),(8.35,2.1))
net(a,[8.6,9.5,10.4],[5,4,3],4.2); a.text(9.5,3.65,'Fully connected',ha='center',va='center',fontsize=11)
a.text(4.4,.45,'Feature extraction',ha='center'); a.text(9.5,.45,'Classification',ha='center'); a.plot([.1,7.9],[.8,.8],c=E); a.plot([8.4,10.7],[.8,.8],c=E); save(f,'cnn.png')
# convolution (values computed)
I=np.array([[1,0,2,1,0],[0,1,3,1,1],[2,1,0,2,0],[1,0,1,3,1],[0,2,1,0,1]]);K=np.array([[1,0,-1]]*3); C=np.array([[(I[i:i+3,j:j+3]*K).sum() for j in range(3)] for i in range(3)])
f,a=ax(8,2.8,10,3.6); grid(a,.1,.3,I,col=lambda i,j:O if i<3 and j<3 else 'white'); grid(a,4.3,.9,K); grid(a,7.6,.9,C,col=lambda i,j:O if i==j==0 else 'white')
a.text(3.7,1.8,'$*$',fontsize=22,ha='center',va='center'); a.text(6.85,1.8,'=',fontsize=20,ha='center',va='center')
for x,s in((1.6,'Input'),(5.2,'Kernel'),(8.5,'Feature map')): a.text(x,3.5,s,ha='center',va='center')
save(f,'convolution.png')
# pooling
I=np.array([[12,20,30,0],[8,12,2,0],[34,70,37,4],[112,100,25,14]]); cs=[['#cfe0f3',O],['#d5ead0','#f0d4e4']]
f,a=ax(8,2.7,10,3.4); grid(a,.4,.3,I,.65,lambda i,j:cs[i//2][j//2])
q=I.reshape(2,2,2,2).transpose(0,2,1,3).reshape(2,2,4); grid(a,5,.9,q.max(2),.7,lambda i,j:cs[i][j]); grid(a,8,.9,q.mean(2).astype(int),.7,lambda i,j:cs[i][j]); assert (q.mean(2)%1==0).all()
arr(a,(3.2,1.6),(4.8,1.6)); a.text(4,1.85,'2×2, stride 2',ha='center',fontsize=10)
for x,s in((1.7,'Input'),(5.7,'Max pooling'),(8.7,'Average pooling')): a.text(x,3.2,s,ha='center',va='center')
save(f,'pooling.png')
# relu
f,a=plt.subplots(figsize=(4.4,2.7)); x=np.linspace(-5,5,101); a.plot(x,np.maximum(x,0),c=E,lw=2); a.set_xlabel('Input $x$'); a.set_ylabel('$\\max(0, x)$'); a.grid(alpha=.3); a.spines[['top','right']].set_visible(False); save(f,'relu.png')
# fc & dropout
f,a=ax(6,2.8,7,3.7); net(a,[.6,2.5,4.4,6.3],[5,6,4,3],3.6,r=.17); save(f,'fully_connected.png')
f,a=ax(8,2.7,10,3.7); net(a,[.5,2.2,3.9],[4,5,2],3.2,r=.17); net(a,[6,7.7,9.4],[4,5,2],3.2,skip={(0,1),(1,0),(1,3)},r=.17); a.text(2.2,3.5,'Without dropout',ha='center'); a.text(7.7,3.5,'With dropout',ha='center'); save(f,'dropout.png')
# ResNet-50
f,a=ax(8,3.6,12,5); S=['Input\n224×224','7×7 conv,\nmax pool','Stage 1\n3 blocks\n256','Stage 2\n4 blocks\n512','Stage 3\n6 blocks\n1024','Stage 4\n3 blocks\n2048','Average\npool, FC']
for k,s in enumerate(S):
    box(a,.05+1.72*k,3.2,1.4,1.5,s,fs=10.5)
    if k<6: arr(a,(1.46+1.72*k,3.95),(1.76+1.72*k,3.95))
for k,s in enumerate(['1×1 conv','3×3 conv','1×1 conv']): box(a,2.2+2.3*k,.7,1.8,.8,s,fc='#fdf1e3'); 
arr(a,(1.2,1.1),(2.18,1.1));arr(a,(4.02,1.1),(4.48,1.1));arr(a,(6.32,1.1),(6.78,1.1));arr(a,(8.62,1.1),(9.2,1.1)); a.add_patch(Circle((9.45,1.1),.24,fc='white',ec=E,lw=1.4)); a.text(9.45,1.1,'+',ha='center',va='center',fontsize=15); arr(a,(9.7,1.1),(10.6,1.1))
a.plot([1.6,1.6,9.45],[1.1,2.2,2.2],c=E,lw=1.5); arr(a,(9.45,2.2),(9.45,1.36)); a.text(5.5,2.4,'shortcut connection',ha='center',fontsize=11); a.text(5.5,.2,'One residual (bottleneck) block',ha='center',fontsize=11); save(f,'resnet50.png')
# BiomedCLIP
f,a=ax(8,1.9,12,2.4); S=['Input\n224×224','Split into\n16×16\npatches','Patch and\nposition\nembedding','Vision\ntransformer\n(12 layers)','Image\nfeatures','Classifier']
for k,s in enumerate(S):
    box(a,.05+2.02*k,.4,1.65,1.6,s,fs=10.5)
    if k<5: arr(a,(1.71+2.02*k,1.2),(2.06+2.02*k,1.2))
save(f,'biomedclip.png')
# k-fold
f,a=ax(8,3.1,11,4.3); a.add_patch(Rectangle((1.4,3.5),6.6,.55,fc=B,ec=E)); a.text(4.7,3.775,'Development patients',ha='center',va='center'); a.add_patch(Rectangle((8.3,3.5),2.4,.55,fc=O,ec=E)); a.text(9.5,3.775,'External test patients',ha='center',va='center',fontsize=10.5)
for i in range(5):
    y=2.7-.55*i; a.text(1.2,y+.22,f'Split {i+1}',ha='right',va='center')
    for j in range(5): a.add_patch(Rectangle((1.4+1.32*j,y),1.28,.44,fc='#d5ead0' if i==j else B,ec=E)); a.text(2.04+1.32*j,y+.22,'Validation' if i==j else 'Training',ha='center',va='center',fontsize=10)
a.text(9.5,1.75,'Used once,\nfor the final model',ha='center',va='center',fontsize=11); arr(a,(9.5,2.2),(9.5,3.42)); save(f,'kfold.png')
# confusion block
f,a=ax(5,2.6,6.6,3.4)
for x,y,s,c in((1.2,1.9,'True Positive (TP)',B),(3.8,1.9,'False Negative (FN)','white'),(1.2,.7,'False Positive (FP)','white'),(3.8,.7,'True Negative (TN)',B)): a.add_patch(Rectangle((x,y),2.6,1.2,fc=c,ec=E)); a.text(x+1.3,y+.6,s,ha='center',va='center',fontsize=11)
a.text(3.8,.25,'Predicted class',ha='center'); a.text(.6,1.9,'True class',rotation=90,ha='center',va='center'); save(f,'confusion_block.png')
# charts
f,a=plt.subplots(figsize=(6.2,3)); g=['Normal','Mild','Moderate','Severe']; x=np.arange(4)
for d,v,l,c in((-.2,[104,89,11,0],'Local dataset',E),(.2,[17,20,8,10],'Byra dataset','#d98a3d')):
    b=a.bar(x+d,v,.38,label=l,color=c); a.bar_label(b,padding=2,fontsize=10)
a.set_xticks(x,g); a.set_ylabel('Number of patients'); a.set_ylim(0,120); a.legend(frameon=False); a.spines[['top','right']].set_visible(False); save(f,'distribution.png')
f,a=plt.subplots(figsize=(5,2.9)); X=[25,50,75,100];Y=[.09,.11,.20,.25]; a.plot(X,Y,'-o',c=E,lw=2)
for p,q in zip(X,Y): a.annotate(f'{q:.2f}',(p,q),(0,7),textcoords='offset points',ha='center',fontsize=11)
a.set_xticks(X); a.set_xlabel('Training patients used (%)'); a.set_ylabel('Quadratic-weighted kappa'); a.set_ylim(0,.32); a.grid(alpha=.3); a.spines[['top','right']].set_visible(False); save(f,'learning_curve.png')
def cm(M,lab,n,yl):
    M=np.array(M); f,a=plt.subplots(figsize=(4.1,3.5)); R=M/M.sum(1,keepdims=True); im=a.imshow(R,cmap='Blues',vmin=0,vmax=1)
    for i in range(len(M)):
        for j in range(len(M)): a.text(j,i,M[i,j],ha='center',va='center',color='white' if R[i,j]>.55 else 'black')
    a.set_xticks(range(len(M)),lab); a.set_yticks(range(len(M)),lab); a.set_xlabel('Predicted grade'); a.set_ylabel(yl); c=f.colorbar(im,fraction=.046); c.set_label('Share of row'); save(f,n)
cm([[12,2,0,0],[10,5,0,1],[2,3,0,1],[2,1,2,3]],g,'confusion_byra.png','Biopsy grade')
cm([[54,34],[25,53]],['Normal','Steatosis'],'confusion_binary.png','Sonologist grade')
# augmentation on a public Byra image (CC BY 4.0)
import scipy.io; from PIL import Image, ImageFilter, ImageEnhance
m=scipy.io.loadmat('E:/thesis/data/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat'); d=m['data'].ravel(); im=Image.fromarray(np.asarray(d[20]['images'])[0].astype(np.uint8)); pass
im=im.resize((448,448)); V=[('Original',im),('Horizontal flip',im.transpose(Image.FLIP_LEFT_RIGHT)),('Rotation (10°)',im.rotate(10)),('Resized crop',im.crop((30,30,435,435)).resize((448,448))),('Brightness (+5%)',ImageEnhance.Brightness(im).enhance(1.05)),('Blur',im.filter(ImageFilter.GaussianBlur(2)))]
f,A=plt.subplots(2,3,figsize=(7,4.9))
for a,(t,i) in zip(A.ravel(),V): a.imshow(i,cmap='gray',vmin=0,vmax=255); a.set_title(t,fontsize=12); a.axis('off')
save(f,'augmentation.png')
