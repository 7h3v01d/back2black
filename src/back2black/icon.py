"""The app icon, drawn in code so no binary asset has to ship with the package."""
from PIL import Image, ImageDraw, ImageFilter

BLACK, PANEL, ORANGE = (16, 17, 18), (26, 28, 30), (255, 122, 0)


def make_icon(size=256):
    """Dark tile with an orange-glowing cut-out circle: subject kept, background gone."""
    s = 4 * size                                    # draw large, shrink for smooth edges
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, s - 1, s - 1), radius=int(s * 0.22), fill=BLACK)
    inset = int(s * 0.04)
    d.rounded_rectangle((inset, inset, s - 1 - inset, s - 1 - inset), radius=int(s * 0.19),
                        outline=(44, 47, 51), width=max(2, s // 90))

    c, r = s // 2, int(s * 0.27)
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse((c - r, c - r, c + r, c + r), outline=ORANGE + (255,),
                                 width=int(s * 0.07))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(s * 0.03)))
    d = ImageDraw.Draw(img)
    d.ellipse((c - r, c - r, c + r, c + r), fill=PANEL, outline=ORANGE, width=max(3, s // 55))
    # transparency-checker hint inside the subject
    cell = s // 14
    clip = Image.new("L", (s, s), 0)
    ImageDraw.Draw(clip).ellipse((c - r + s // 60, c - r + s // 60, c + r - s // 60,
                                  c + r - s // 60), fill=255)
    chk = Image.new("RGBA", (s, s), (32, 34, 37, 255))
    cd = ImageDraw.Draw(chk)
    for y in range(0, s, cell):
        for x in range(0, s, cell):
            if (x // cell + y // cell) % 2 == 0:
                cd.rectangle((x, y, x + cell - 1, y + cell - 1), fill=(60, 64, 68, 255))
    img.paste(chk, (0, 0), clip)
    return img.resize((size, size), Image.LANCZOS)
