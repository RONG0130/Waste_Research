"""Local mask review GUI. Run from the project with Python 3.11+ and Pillow."""
import csv
import os
import shutil
from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox
from collections import Counter
from PIL import Image, ImageTk, ImageOps

DATA = Path(__file__).resolve().parent / 'dataset'
CSV = DATA / 'mask_review.csv'
REASONS = ['object_missing', 'background_leakage', 'wrong_object', 'multiple_objects', 'invalid_mask', 'unclear_boundary', 'other']

class Review:
    def __init__(self, root):
        self.root = root
        with CSV.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            self.fields = reader.fieldnames or []
            self.rows = list(reader)
        required = {'image_id','image_path','mask_path','label','status','reason'}
        if not required <= set(self.fields) or not self.rows:
            raise ValueError('CSV missing required columns or rows')
        if len({r['image_id'] for r in self.rows}) != len(self.rows):
            raise ValueError('Duplicate image_id')
        if any(r['status'] not in ('pending','approved','rejected') for r in self.rows):
            raise ValueError('Unknown status in CSV')
        self.snapshot = CSV.read_bytes()
        backup = CSV.with_name('mask_review_backup_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.csv')
        shutil.copy2(CSV, backup)
        self.i = next((i for i,r in enumerate(self.rows) if r['status']=='pending'), 0)
        root.title('Garbage Mask Review')
        root.geometry('1150x800')
        root.minsize(850,650)
        self.info = ttk.Label(root, font=('Arial',12)); self.info.pack(pady=8)
        self.progress = ttk.Progressbar(root, maximum=len(self.rows)); self.progress.pack(fill='x', padx=20)
        self.stats = ttk.Label(root); self.stats.pack(pady=5)
        panel = ttk.Frame(root); panel.pack(fill='both', expand=True, padx=10)
        self.views=[]
        for j,title in enumerate(['Original','Binary mask','Mask overlay']):
            panel.columnconfigure(j,weight=1,uniform='images')
            frame=ttk.Frame(panel); frame.grid(row=0,column=j,sticky='nsew',padx=4)
            ttk.Label(frame,text=title).pack()
            label=ttk.Label(frame,anchor='center'); label.pack(fill='both',expand=True); self.views.append(label)
        panel.rowconfigure(0,weight=1)
        self.reason=tk.StringVar(); self.note=tk.StringVar()
        bar=ttk.Frame(root); bar.pack(pady=5)
        ttk.Label(bar,text='Reject reason:').pack(side='left')
        self.combo=ttk.Combobox(bar,textvariable=self.reason,values=REASONS,state='readonly',width=25); self.combo.pack(side='left',padx=5)
        ttk.Label(bar,text='Other / note:').pack(side='left')
        self.entry=ttk.Entry(bar,textvariable=self.note,width=30); self.entry.pack(side='left')
        buttons=ttk.Frame(root); buttons.pack(pady=8)
        for title,cmd in [('Previous (←)',lambda:self.move(-1)),('Approve (A)',lambda:self.mark('approved')),('Reject (R)',lambda:self.mark('rejected')),('Next (→)',lambda:self.move(1)),('Next pending (N)',self.next_pending),('Reset pending',lambda:self.mark('pending'))]:
            ttk.Button(buttons,text=title,command=cmd).pack(side='left',padx=4)
        self.detail=ttk.Label(root,wraplength=1000); self.detail.pack(pady=5)
        self.classes=ttk.Label(root,wraplength=1000); self.classes.pack(pady=5)
        ttk.Label(root,text='Saved after each decision. Close Excel before reviewing. A/R shortcuts disabled while editing text.').pack(pady=5)
        for key,cmd in [('a',lambda:self.mark('approved')),('r',lambda:self.mark('rejected')),('n',self.next_pending),('Left',lambda:self.move(-1)),('Right',lambda:self.move(1))]:
            root.bind('<'+key+'>',lambda e,c=cmd:self.shortcut(e,c))
        self.show()
    def shortcut(self,e,cmd):
        if isinstance(e.widget,(ttk.Entry,ttk.Combobox,tk.Entry)): return
        cmd(); return 'break'
    def move(self,d):
        self.i=max(0,min(len(self.rows)-1,self.i+d)); self.show()
    def next_pending(self):
        for d in range(1,len(self.rows)+1):
            i=(self.i+d)%len(self.rows)
            if self.rows[i]['status']=='pending': self.i=i; self.show(); return
        messagebox.showinfo('Review','No pending rows remain.')
    def show(self):
        r=self.rows[self.i]; counts=Counter(x['status'] for x in self.rows)
        self.info.config(text=f"{self.i+1}/{len(self.rows)} | {r['label']} | {r['image_id']} | {r['status']}")
        self.progress['value']=len(self.rows)-counts['pending']
        self.stats.config(text=' | '.join(f'{s}: {counts[s]}' for s in ('approved','rejected','pending')))
        self.classes.config(text='Approved by class: '+ ' | '.join(f'{k}: {sum(x["label"]==k and x["status"]=="approved" for x in self.rows)}' for k in sorted({x['label'] for x in self.rows})))
        reason,_,note=r['reason'].partition(': ')
        self.reason.set(reason if reason in REASONS else ('other' if reason else ''))
        self.note.set(note if reason in REASONS else r['reason'])
        self.valid=False; self.photos=[]
        for v in self.views: v.config(image='',text='')
        try:
            with Image.open(DATA/r['image_path']) as im: original=im.convert('RGB')
            with Image.open(DATA/r['mask_path']) as im: mask=im.convert('L')
            if original.size != mask.size: raise ValueError('Mask size differs from original')
            mask=mask.point(lambda x:255 if x>0 else 0)
            self.valid=mask.getextrema()==(0,255)
            tint=Image.blend(original,Image.new('RGB',original.size,(0,255,80)),0.45)
            overlay=Image.composite(tint,original,mask)
            for v,im in zip(self.views,[original,mask,overlay]):
                im.thumbnail((350,410)); photo=ImageTk.PhotoImage(im); self.photos.append(photo); v.config(image=photo)
            self.detail.config(text=f"{original.width} × {original.height} | Green = foreground | " + ('Inspect object completeness and background leakage.' if self.valid else 'Empty/full mask: cannot approve.'))
        except Exception as e:
            self.valid=False; self.detail.config(text=f'Image/mask error: {e}'); self.views[0].config(text='Cannot load image or mask')
    def save(self):
        if CSV.read_bytes()!=self.snapshot: raise RuntimeError('CSV changed externally. Close and reopen reviewer to avoid overwriting changes.')
        tmp=CSV.with_suffix('.csv.tmp')
        try:
            with tmp.open('w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=self.fields); writer.writeheader(); writer.writerows(self.rows); f.flush(); os.fsync(f.fileno())
            os.replace(tmp,CSV)
            self.snapshot=CSV.read_bytes()
        finally:
            if tmp.exists(): tmp.unlink()
    def mark(self,status):
        if status=='approved' and not self.valid:
            messagebox.showwarning('Invalid mask','Cannot approve an unreadable, empty, full or mismatched mask.'); return
        reason=''
        if status=='rejected':
            reason=self.reason.get().strip(); note=self.note.get().strip()
            if not reason or (reason=='other' and not note):
                messagebox.showwarning('Reason required','Choose a rejection reason; Other requires a note.'); self.combo.focus_set(); return
            if note: reason+=': '+note
        r=self.rows[self.i]; old=r.copy(); r.update(status=status,reason=reason)
        try: self.save()
        except Exception as e:
            r.update(old); messagebox.showerror('Save failed',str(e)); return
        self.root.focus_set()
        if status=='pending': self.show(); return
        self.show(); self.next_pending()

if __name__=='__main__':
    root=tk.Tk()
    try: app=Review(root)
    except Exception as e:
        messagebox.showerror('Cannot start',str(e)); root.destroy()
    else: root.mainloop()
