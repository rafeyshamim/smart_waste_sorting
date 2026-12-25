import struct
import zlib
from io import BytesIO

import pytest
import torch
from PIL import Image

import app as web
import predict
import train_model


@pytest.fixture
def client():
    return web.app.test_client()


@pytest.fixture(scope='module')
def committed_model():
    return predict.WasteClassifier()


@pytest.fixture
def use_model(monkeypatch, committed_model):
    monkeypatch.setattr(web, 'get_classifier', lambda: committed_model)


def image_bytes(image_format='PNG', mode='RGB', size=(40, 30)):
    buffer = BytesIO()
    Image.new(mode, size).save(buffer, image_format)
    return buffer.getvalue()


def huge_png():
    """A PNG of a few bytes that claims to be 20000x20000 pixels"""
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    header = struct.pack('>IIBBBBB', 20000, 20000, 8, 2, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', b'') + chunk(b'IEND', b'')


def post(client, data, name='photo.png'):
    return client.post('/predict', data={'photo': (BytesIO(data), name)})


def test_local_and_no_debugger_by_default(monkeypatch):
    for name in ('HOST', 'PORT', 'FLASK_DEBUG'):
        monkeypatch.delenv(name, raising=False)
    assert web.run_options() == {'host': '127.0.0.1', 'port': 5000, 'debug': False}
    monkeypatch.setenv('FLASK_DEBUG', '1')
    assert web.run_options()['debug'] is True
    monkeypatch.setenv('FLASK_DEBUG', '0')
    assert web.run_options()['debug'] is False


def test_home_page(client):
    assert client.get('/').status_code == 200


@pytest.mark.parametrize('image_format,mode', [('PNG', 'RGBA'), ('JPEG', 'L'), ('GIF', 'P'), ('WEBP', 'RGB')])
def test_prediction(client, use_model, image_format, mode):
    response = post(client, image_bytes(image_format, mode))
    assert response.status_code == 200
    prediction = response.get_json()['prediction']
    assert prediction['class'] in predict.CLASSES
    assert sum(prediction['all_probabilities'].values()) == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize('data', [
    b'not an image',
    image_bytes()[:60],
    image_bytes('BMP'),
    huge_png(),
])
def test_bad_images_are_refused(client, use_model, data):
    response = post(client, data)
    assert response.status_code == 400
    assert response.get_json() == {'error': 'The file is not a readable image, or it is too large.'}


def test_pixel_limit(monkeypatch):
    monkeypatch.setattr(predict, 'MAX_IMAGE_PIXELS', 40 * 30 - 1)
    with pytest.raises(predict.InvalidImageError, match='too large'):
        predict.load_image(BytesIO(image_bytes()))


def test_too_large_upload_gets_json(client):
    response = post(client, b'0' * (16 * 1024 * 1024 + 1))
    assert response.status_code == 413
    assert '16 MB' in response.get_json()['error']


def test_internal_errors_are_logged_but_not_shown(client, monkeypatch, caplog):
    def broken():
        raise RuntimeError('secret path /home/someone')
    monkeypatch.setattr(web, 'get_classifier', broken)
    response = post(client, image_bytes())
    assert response.status_code == 500
    assert 'secret path' not in response.get_data(as_text=True)
    assert 'secret path' in caplog.text


def test_missing_model_refuses_to_predict(client, monkeypatch, tmp_path):
    missing = tmp_path / 'none.pth'
    with pytest.raises(predict.ModelNotFoundError, match='train_model.py'):
        predict.WasteClassifier(str(missing))
    monkeypatch.setattr(web, 'get_classifier', lambda: predict.WasteClassifier(str(missing)))
    response = post(client, image_bytes())
    assert response.status_code == 503
    assert 'model is not installed' in response.get_json()['error']
    assert str(missing) not in response.get_data(as_text=True)


def test_model_file_cannot_run_code(tmp_path):
    class Payload:
        def __reduce__(self):
            return (open, (str(tmp_path / 'hacked'), 'w'))
    path = tmp_path / 'model.pth'
    torch.save(Payload(), path)
    with pytest.raises(Exception, match='[Ww]eights.only'):
        predict.WasteClassifier(str(path))
    assert not (tmp_path / 'hacked').exists()


def test_split_does_not_depend_on_file_system_order(monkeypatch, tmp_path):
    for name in train_model.CLASSES:
        (tmp_path / name).mkdir()
        for i in range(20):
            (tmp_path / name / f'{name}{i}.jpg').touch()
    listdir = train_model.os.listdir
    monkeypatch.setattr(train_model.os, 'listdir', lambda path: sorted(listdir(path)))
    first = train_model.split_dataset(*train_model.load_dataset(str(tmp_path)))
    monkeypatch.setattr(train_model.os, 'listdir', lambda path: sorted(listdir(path), reverse=True))
    assert train_model.split_dataset(*train_model.load_dataset(str(tmp_path))) == first

    train, validation, test = map(set, first[:3])
    assert (len(train), len(validation), len(test)) == (84, 18, 18)
    assert len(train | validation | test) == 120
