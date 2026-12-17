import csv
import json
import struct
import tempfile
import unittest
from pathlib import Path
from glass import read, render, np, Image


class GlassTests(unittest.TestCase):
    def test_capture_bits(self):
        with open('Int.csv') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),320)
        for row in rows:
            bits = int(row['routing_weight_bf16_hex'],16)
            self.assertEqual(struct.unpack('>f',struct.pack('>I',bits<<16))[0],
                             float(row['routing_weight']))

    def test_json_and_csv(self):
        data = read('Int.csv')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'capture.json'
            layers = [dict(experts=[e for e,w in l], weights=[w for e,w in l]) for l in data]
            p.write_text(json.dumps(dict(tokens=[{},dict(layers=layers)])))
            self.assertEqual(read(p,1),data)
            layers[0]['weights'][0] = -1
            p.write_text(json.dumps(dict(tokens=[dict(layers=layers)])))
            with self.assertRaises(ValueError):
                read(p)

    def test_missing(self):
        with self.assertRaises(ValueError):
            read('Int.csv',1)

    def test_repeat_and_change(self):
        data = read('Int.csv')
        mark = render(data,96).tobytes()
        self.assertEqual(mark,render(data,96).tobytes())
        data[0][0] = (37,data[0][0][1])
        self.assertNotEqual(mark,render(data,96).tobytes())

    def test_exports(self):
        day = np.asarray(Image.open('FastInk-Glass.png'))
        night = np.asarray(Image.open('FastInk-Night.png'))
        clear = np.asarray(Image.open('FastInk-Clear.png'))
        self.assertTrue(np.array_equal(night,255-day))
        self.assertTrue(np.array_equal(night,clear[:,:,1]))
        self.assertTrue((day[850:1550,850:1550]==255).all())
        self.assertEqual(day.min(),0)
        self.assertTrue((day[[0,-1],:]==255).all())
        self.assertTrue((day[:,[0,-1]]==255).all())

    def test_icons(self):
        """README icons: the mark on a disc of its page colour, transparent corners, as disc.py makes them."""
        from disc import strip
        clear = Image.open('FastInk-Clear.png').getchannel('A')
        for name, mark, page in (('ink.png', 0, (255, 255, 255)), ('chalk.png', 255, (13, 17, 23))):
            a = np.asarray(Image.open(name).convert('RGBA')).astype(int)
            self.assertEqual(a.shape, (480, 480, 4))
            self.assertTrue((a[[0, 0, -1, -1], [0, -1, 0, -1], 3] == 0).all())
            self.assertEqual(tuple(a[240, 240]), page + (255,))
            self.assertTrue((a[:, :, 3][76:404, 76:404] == 255).all())   # inside the disc
            self.assertGreater((np.abs(a[:, :, :3] - mark).max(axis=2) < 32).sum(), 2000)
            page_name = 'light' if mark == 0 else 'dark'
            self.assertTrue(np.array_equal(np.asarray(strip([clear], page_name, 480)), a))
