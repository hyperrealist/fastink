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
