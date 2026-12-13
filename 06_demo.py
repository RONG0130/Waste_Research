from common import *
svm,net=load_models()
import gradio as gr
def demo(image,mask,ratio,direction,model_name):
    if image is None or mask is None: raise gr.Error('請上傳影像與遮罩')
    im=image.convert('RGB'); m=np.asarray(mask.convert('L'))>127
    out,actual=occlude(im,m,ratio/100,direction)
    def classify(a):
        if model_name=='HOG_SVM': return CLASSES[int(svm.predict(hog_feature(a)[None])[0])]
        with torch.inference_mode(): p=net(eval_tf(a)[None].to(device)).softmax(1)[0].cpu().numpy()
        return f'{CLASSES[p.argmax()]} (softmax {p.max():.1%})'
    return out,classify(im),classify(out),f'{actual:.2%}'
app=gr.Interface(demo,[gr.Image(type='pil',label='原圖'),gr.Image(type='pil',label='二值遮罩'),gr.Slider(25,100,value=50,step=25,label='可見比例 %'),gr.Dropdown(['top','bottom','left','right'],value='top'),gr.Dropdown(['ResNet18','HOG_SVM'],value='ResNet18')],[gr.Image(label='遮蔽影像'),gr.Textbox(label='原圖預測'),gr.Textbox(label='遮蔽預測'),gr.Textbox(label='實際可見比例')])
app.launch(share=False,inbrowser=True)