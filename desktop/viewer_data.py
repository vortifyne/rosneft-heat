"""Read organizer viewer workbooks without writing to the input folder."""
from pathlib import Path
import re

_NUMBER = rb'([-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][-+]?[0-9]+)?)'
_ROW = re.compile(rb'<row r="([0-9]+)">' + b''.join(
    rb'<c r="' + bytes([letter]) + rb'\1" t="n"><v>' + _NUMBER + rb'</v></c>'
    for letter in range(ord('A'), ord('I'))) + rb'</row>')


# Read ordinary inline headers from the already decompressed first block
# Shared strings, escaped text and non-ASCII encodings go through openpyxl
_HEADER = re.compile(b''.join(
    rb'<c r="' + bytes([letter]) + rb'1"(?: s="[0-9]+")? t="inlineStr"><is><t>([^<&\r\n]+)</t></is></c>'
    for letter in range(ord('A'), ord('I'))))


def numeric_sheet(book, sheet, cancelled, ages_only=False):
    """Read canonical eight-column worksheets in blocks, or defer to Excel."""
    import numpy as np
    import pandas as pd
    if not hasattr(sheet, '_worksheet_path'):
        return None
    with book._archive.open(sheet._worksheet_path) as raw:
        _, marker, rest = raw.read(65536).partition(b'<sheetData><row r="1">')
        header, close, rest = rest.partition(b'</row>')
        if not marker or not close:
            return None
        inline = _HEADER.fullmatch(header) if header.isascii() else None
        columns = [name.decode('ascii') for name in inline.groups()] if inline else next(sheet.values, ())
        if (len(columns) != 8 or not all(isinstance(name, str) and name for name in columns)
                or len(set(columns)) != 8 or not compatible(columns)):
            return None
        ages = set()
        chunks = []
        next_row = 2
        while True:
            if cancelled():
                raise InterruptedError('Loading stopped')
            body, end, _ = rest.partition(b'</sheetData>')
            stop = len(body) if end else body.rfind(b'</row>') + len(b'</row>')
            if not end and stop < len(b'</row>'):
                stop = 0
            pos = 0
            values = bytearray()
            for match in _ROW.finditer(body, 0, stop):
                if match.start() != pos or int(match[1]) != next_row:
                    return None
                next_row += 1
                if ages_only:
                    ages.add(match[3])
                else:
                    values.extend(b' '.join(match.groups()[1:]))
                    values.append(32)
                pos = match.end()
            if pos != stop:
                return None
            if values:
                chunks.append(np.fromstring(bytes(values), sep=' ').reshape(-1, 8))
            if end:
                break
            block = raw.read(512 * 1024)
            if not block or len(body) - stop > 65536:
                return None
            rest = body[stop:] + block
        if ages_only and next_row > 2:
            return ages
        if chunks:
            return pd.DataFrame(np.concatenate(chunks), columns=columns)
        return None


def compatible(columns):
    required = {'X', 'Time_Ma', 'Z_Top [m]', 'Z_Bot [m]', 'Z_Aver [m]'}
    return required.issubset(columns) and all(
        any(str(c).startswith(part) and '[' in str(c) for c in columns)
        for part in ('Top', 'Bot', 'Aver'))


def read_layers(path, *, properties_only=False, cancelled=lambda: False):
    """Read dense organizer sheets directly and delegate other layouts to pandas."""
    import pandas as pd
    with pd.ExcelFile(path, engine='openpyxl') as book:
        layers = {}
        for sheet in book.book.worksheets:
            if cancelled():
                raise InterruptedError('Loading stopped')
            sheet.reset_dimensions()
            frame = numeric_sheet(book.book, sheet, cancelled)
            if frame is None:
                if properties_only and not compatible(next(sheet.values, ())):
                    return {}
                frame = pd.read_excel(book, sheet.title)
            layers[sheet.title] = frame
        return layers


def configuration_ages(path, cancelled):
    import pandas as pd
    ages = set()
    with pd.ExcelFile(path, engine='openpyxl') as book:
        for sheet in book.book.worksheets:
            if cancelled():
                raise InterruptedError('Loading stopped')
            sheet.reset_dimensions()
            values = numeric_sheet(book.book, sheet, cancelled, ages_only=True)
            if values is None:
                values = pd.read_excel(book, sheet.title).iloc[:, 1].unique()
            ages.update(float(format(float(age), '.15g')) for age in values)
    if len(ages) < 2:
        raise ValueError('At least two configuration ages are required.')
    return tuple(sorted(ages, reverse=True))


def load_directory(directory, emit=lambda _: None, cancelled=lambda: False, *, prepare=None):
    data, properties, units = {}, [], {}
    files = sorted(path for path in Path(directory).iterdir()
                   if path.suffix.lower() == '.xlsx' and not path.name.startswith('~$'))
    if not files:
        raise ValueError('The selected folder contains no XLSX files.')
    for path in files:
        if cancelled():
            raise InterruptedError('Loading stopped')
        emit(f'Loading {path.name}')
        try:
            layers = read_layers(path, properties_only=True, cancelled=cancelled)
            if not layers:
                emit(f'Skipped {path.name}: not a layer-property workbook')
                continue
            prop = path.stem
            properties.append(prop)
            data[prop] = prepare(layers) if prepare is not None else layers
            column = next(name for name in next(iter(layers.values())).columns
                          if name.startswith('Aver') and '[' in name)
            units[prop] = column.split('[', 1)[1].rstrip(']')
        except InterruptedError:
            raise
        except Exception as error:
            raise ValueError(f'{path.name}: {error}') from error
    if not properties:
        raise ValueError('No compatible layer-property workbooks were found.')
    return data, properties, units
