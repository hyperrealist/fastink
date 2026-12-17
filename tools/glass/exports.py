from glass import Image, read, render

if __name__ == '__main__':
    a=render(read('Int.csv'),2400)
    a.point(lambda x:255-x).save('FastInk-Glass.png')
    a.save('FastInk-Night.png')
    im=Image.new('LA',a.size)
    im.putalpha(a)
    im.save('FastInk-Clear.png')
    a.resize((900,900),Image.Resampling.LANCZOS).point(lambda x:255-x).save('../glass-preview.png')
