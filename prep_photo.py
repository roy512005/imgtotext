import cv2,numpy as np
im=cv2.imread("/Users/anupamroy/Downloads/ChatGPT Image Jul 23, 2026, 09_21_16 AM.png")
print(im.shape)
h,w=im.shape[:2]
sx=w/842.0
x0,x1,y0,y1=[int(v*sx) for v in (70,790,320,1480)]
c=im[y0:y1,x0:x1]
g=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY)
g=cv2.createCLAHE(3.0,(6,6)).apply(g); b=cv2.GaussianBlur(g,(0,0),6); g=cv2.addWeighted(g,1.8,b,-0.8,0)
g=(255*(g/255.0)**1.15).astype(np.float32)
g=np.clip(g,0,255); g=22+g*(233/255.0)               # lift shadows: hair/beard/shirt stay visible
H,W=g.shape
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
cx,cy=W*0.50,H*0.42
r=np.sqrt(((xx-cx)/(W*0.50))**2+((yy-cy)/(H*0.62))**2)
m=np.clip((1.05-r)/0.35,0,1); m=m*m*(3-2*m)
out=(g*m).astype(np.uint8)
out=cv2.resize(out,(420,int(420*H/W)),interpolation=cv2.INTER_AREA)
cv2.imwrite("/private/tmp/claude-501/s/107668595799/scratchpad/face.jpg",out,[cv2.IMWRITE_JPEG_QUALITY,88])
cv2.imwrite("/private/tmp/claude-501/s/107668595799/scratchpad/face_preview.png",out)
print(out.shape)

# ---- colour version: keep real colours, but make its brightness match the tuned grey ----
go=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY).astype(np.float32)
ratio=(g/np.maximum(go,8))[...,None]
col=np.clip(c.astype(np.float32)*ratio,0,255).astype(np.uint8)
hsv=cv2.cvtColor(col,cv2.COLOR_BGR2HSV).astype(np.float32)
hsv[...,1]=np.clip(hsv[...,1]*1.35,0,255)
col=cv2.cvtColor(hsv.astype(np.uint8),cv2.COLOR_HSV2BGR)
col=(col.astype(np.float32)*m[...,None]).astype(np.uint8)
col=cv2.resize(col,(420,int(420*H/W)),interpolation=cv2.INTER_AREA)
cv2.imwrite("/private/tmp/claude-501/s/107668595799/scratchpad/face_color.jpg",col,[cv2.IMWRITE_JPEG_QUALITY,88])
