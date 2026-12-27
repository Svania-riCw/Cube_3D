from model import *
import ctypes as ct
def render(s,W,angle=0,pitch=90,span=3,up=0):
 lib=ct.CDLL(str(D/'bake.so'))
 def ptr(x):return ct.c_void_p(x.ctypes.data)
 a=np.load(D/(s+'uv.npz'));p=a['v'];f=a['f'];uv=np.c_[a['uv'],np.zeros(len(p))].astype('f')
 tex=cv2.imread(str(D/(s+'atlas.jpg')))
 t,r=np.deg2rad([angle,pitch]);ca,sa=np.cos(t),np.sin(t);ce,se=np.cos(r),np.sin(r)
 R=np.array([[ca,sa,0],[sa*se,-ca*se,-ce],[sa*ce,-ca*ce,se]])
 screen=np.ascontiguousarray((p-[0,0,up])@R.T*[W/span,W/span,1]+[W*.5-.5,W*.5-.5,0],dtype='f')
 im=np.full((W,W,3),[38,29,22],np.uint8)
 lib.preview(W,W,len(f),ptr(screen),ptr(uv),ptr(f),tex.shape[1],ptr(tex),ptr(im))
 return im
if __name__=='__main__':
 for s in sys.argv[1:]:
  top=cv2.resize(render(s,2304),(1152,1152),interpolation=cv2.INTER_AREA)
  cv2.imwrite(str(D/(s+'top.png')),top)
  views=[top,render(s,1152,25,24,4.25,.54),render(s,1152,-149,33,4.4,.6)]
  cv2.imwrite(str(D/(s+'preview.jpg')),cv2.resize(np.hstack(views),(1620,540),interpolation=cv2.INTER_AREA))
