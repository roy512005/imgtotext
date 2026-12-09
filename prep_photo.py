import cv2,numpy as np,sys
im=cv2.imread("/Users/anupamroy/Downloads/Arijit_Singh_004_20241118063717_500x500.jpg")
im=cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
x0,x1,y0,y1=[v*2 for v in (70,470,10,450)]
c=im[y0:y1,x0:x1]
g0=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY)
g=cv2.createCLAHE(3.0,(6,6)).apply(g0); b=cv2.GaussianBlur(g,(0,0),6); g=cv2.addWeighted(g,1.8,b,-0.8,0)
g=(255*(np.clip(g,0,255)/255.0)**1.15).astype(np.float32)
g=22+g*(233/255.0)
H,W=g.shape
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
cx,cy=W*0.52,H*0.40
r=np.sqrt(((xx-cx)/(W*0.50))**2+((yy-cy)/(H*0.60))**2)
m=np.ones_like(r)   # no vignette: the picture fills the whole box
ratio=(g/np.maximum(g0.astype(np.float32),8))[...,None]
col=np.clip(c.astype(np.float32)*ratio,0,255).astype(np.uint8)
hsv=cv2.cvtColor(col,cv2.COLOR_BGR2HSV).astype(np.float32); hsv[...,1]=np.clip(hsv[...,1]*1.25,0,255)
col=cv2.cvtColor(hsv.astype(np.uint8),cv2.COLOR_HSV2BGR)
col=(col.astype(np.float32)*m[...,None]).astype(np.uint8)
col=cv2.resize(col,(480,int(480*H/W)),interpolation=cv2.INTER_AREA)
cv2.imwrite("/private/tmp/claude-501/s/107668595799/scratchpad/face2.jpg",col,[cv2.IMWRITE_JPEG_QUALITY,88])
print(col.shape)
