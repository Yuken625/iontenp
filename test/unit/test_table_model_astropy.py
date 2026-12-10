from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from iontenp.core import get_element
from iontenp.table_model.astropy import AstropyTableWriter
from iontenp.table_model.grid import ParameterAxis, SnapshotParameterGrid
from iontenp.table_model.models import (
    GridPointSpectrumRecord,
    TableModelTemplate,
    emission_measure_metadata,
)


def _template() -> TableModelTemplate:
    return TableModelTemplate(
        grid=SnapshotParameterGrid(
            v_shock=ParameterAxis(
                "v_shock",
                np.asarray([1000.0, 2000.0], dtype=np.float64),
            ),
            beta=ParameterAxis(
                "beta",
                np.asarray([0.1, 0.2], dtype=np.float64),
            ),
            tau=ParameterAxis(
                "tau",
                np.asarray([1.0e9, 1.0e10], dtype=np.float64),
            ),
        ),
        energy_edges_keV=np.asarray([0.1, 0.2, 0.3], dtype=np.float64),
        elements=(get_element("H"), get_element("He")),
        metadata={
            **emission_measure_metadata("total_ion_squared"),
            "spectral_backend": "pyatomdb",
            "abundance_table": "angr",
            "initial_ionization": "singly_ionized",
            "n_ion_cm3": 1.0,
            "beta_min": 0.1,
        },
    )


def _records(
    template: TableModelTemplate,
    *,
    spectrum_kind: str = "continuum",
) -> list[GridPointSpectrumRecord]:
    records = []
    for i, values in enumerate(template.grid.iter_parameter_values()):
        spectra = np.full(
            (len(template.elements), template.n_energy_bin),
            float(i + 1),
            dtype=np.float64,
        )
        records.append(
            GridPointSpectrumRecord(
                parameter_values=values,
                spectrum_kind=spectrum_kind,  # type: ignore[arg-type]
                spectra_by_element=spectra,
                base_spectrum=(
                    np.full(template.n_energy_bin, 0.25 * float(i + 1))
                    if spectrum_kind == "continuum"
                    else np.zeros(template.n_energy_bin)
                ),
                metadata={
                    "atomic_data": "atomdb:3.1.3",
                    "spectral_backend": "pyatomdb",
                },
            )
        )
    return records


def _write_valid_table(tmp_path):
    template = _template()
    records = _records(template)
    writer = AstropyTableWriter()
    path = writer.write_table(
        template=template,
        records=records,
        output_dir=tmp_path,
        model_name="grid_contract",
        spectrum_kind="continuum",
        overwrite=True,
    )
    return writer, template, records, path


def _template_with_tau(values: list[float]) -> TableModelTemplate:
    template = _template()
    return replace(
        template,
        grid=replace(
            template.grid,
            tau=ParameterAxis("tau", np.asarray(values, dtype=np.float64)),
        ),
    )


def test_write_table_records_software_versions_in_header(tmp_path):
    base = _template()
    template = replace(
        base,
        metadata={
            **dict(base.metadata),
            "software_versions": {
                "iontenp": "1.0.0rc1",
                "numpy": "2.0.0",
                "scipy": "1.17.1",
                "pyatomdb": None,
                "python": "3.12.0",
            },
        },
    )
    path = AstropyTableWriter().write_table(
        template=template,
        records=_records(template),
        output_dir=tmp_path,
        model_name="versions",
        spectrum_kind="continuum",
        overwrite=True,
    )
    with fits.open(path) as hdul:
        header = hdul[0].header
        assert header["IONTVER"] == "1.0.0rc1"
        assert header["SCIPYVER"] == "1.17.1"
        assert header["PYVER"] == "3.12.0"
        assert "PYADBVER" not in header


def test_writer_rejects_unsupported_error_table():
    with pytest.raises(NotImplementedError, match="does not write table-model flux-error columns"):
        AstropyTableWriter(include_error_table=True)


def test_write_table_rejects_float32_axis_collapse_before_overwrite(tmp_path):
    template = _template_with_tau([1.0e9, 1.0e9 + 1.0])
    writer = AstropyTableWriter()
    path = tmp_path / "collapse_total_ion_squared_cont.mod"
    path.write_bytes(b"existing table")

    with pytest.raises(ValueError, match="tau.*strictly increasing after float32 conversion"):
        writer.write_table(
            template=template,
            records=_records(template),
            output_dir=tmp_path,
            model_name="collapse",
            spectrum_kind="continuum",
            overwrite=True,
        )

    assert path.read_bytes() == b"existing table"


def test_write_empty_template_rejects_float32_axis_collapse(tmp_path):
    template = _template_with_tau([1.0e9, 1.0e9 + 1.0])

    with pytest.raises(ValueError, match="tau.*strictly increasing after float32 conversion"):
        AstropyTableWriter().write_empty_template(
            template=template,
            spectrum_kind="continuum",
            path=tmp_path / "empty.mod",
            model_name="empty",
        )


def test_write_empty_template_writes_valid_extension_checksums(tmp_path):
    path = tmp_path / "empty.mod"

    AstropyTableWriter().write_empty_template(
        template=_template(),
        spectrum_kind="continuum",
        path=path,
        model_name="empty",
    )

    with fits.open(path, checksum=True) as hdul:
        assert "CHECKSUM" not in hdul[0].header
        assert "DATASUM" not in hdul[0].header
        assert tuple(hdu.name for hdu in hdul) == (
            "PRIMARY",
            "PARAMETERS",
            "ENERGIES",
            "SPECTRA",
        )
        for hdu in hdul[1:]:
            assert hdu.verify_checksum() == 1
            assert hdu.verify_datasum() == 1


def test_write_table_rejects_float32_axis_overflow(tmp_path):
    template = _template_with_tau([1.0e38, 1.0e39])

    with pytest.raises(ValueError, match="tau.*non-finite value after float32 conversion"):
        AstropyTableWriter().write_table(
            template=template,
            records=_records(template),
            output_dir=tmp_path,
            model_name="axis_overflow",
            spectrum_kind="continuum",
            overwrite=True,
        )


def test_write_table_rejects_float32_spectrum_overflow(tmp_path):
    template = _template()
    records = _records(template)
    overflowing = np.asarray(records[0].spectra_by_element, dtype=np.float64).copy()
    overflowing[0, 0] = float(np.finfo(np.float32).max) * 2.0
    records[0] = replace(records[0], spectra_by_element=overflowing)

    with pytest.raises(
        ValueError,
        match="Record 0 spectra_by_element.*non-finite value after float32 conversion",
    ):
        AstropyTableWriter().write_table(
            template=template,
            records=records,
            output_dir=tmp_path,
            model_name="spectrum_overflow",
            spectrum_kind="continuum",
            overwrite=True,
        )


def test_write_table_rejects_negative_base_spectrum(tmp_path):
    template = _template()
    records = _records(template)
    records[0] = replace(
        records[0],
        base_spectrum=np.asarray([0.0, -1.0], dtype=np.float64),
    )

    with pytest.raises(ValueError, match="base_spectrum contains negative values"):
        AstropyTableWriter().write_table(
            template=template,
            records=records,
            output_dir=tmp_path,
            model_name="negative_base",
            spectrum_kind="continuum",
            overwrite=True,
        )


def test_write_table_records_grid_contract_and_metadata(tmp_path):
    writer, template, records, path = _write_valid_table(tmp_path)
    writer.validate_written_table(
        path=path,
        template=template,
        records=records,
        model_name="grid_contract",
        spectrum_kind="continuum",
    )

    with fits.open(path) as hdul:
        header = hdul[0].header
        data = hdul["SPECTRA"].data
        assert path.name == "grid_contract_total_ion_squared_cont.mod"
        assert header["MODLNAME"] == "grid_contract_total_ion_squared"
        assert header["GRIDSHAP"] == "2,2,2"
        assert header["NEBIN"] == 2
        assert header["ELEMORD"] == "H,He"
        assert header["EMCONV"] == "total_ion_squared"
        assert header["EMFAM"] == "reference_squared"
        assert header["EMREF"] == "total_ion"
        assert header["SRCUNIT"] == "photons cm^3 s^-1 bin^-1"
        assert header["TVSCALE"] == pytest.approx(1.0e14)
        assert header["TVSCONV"] == "xspec_emission_measure_1e14"
        assert header["ADDROLE"] == "element_emissivity_scale"
        assert header["ADDREF"] == "baseline_plasma_composition"
        assert header["ELSCALE"] == "scale_<symbol>"
        assert bool(header["ABNDEXAC"]) is False
        for removed in (
            "NORMMODE",
            "SPCUNIT",
            "RAWUNIT",
            "SCLCONV",
            "SCLFACT",
            "DENSCALE",
            "XAPEC",
        ):
            assert removed not in header
        assert header["ATOMDATA"] == "atomdb:3.1.3"
        assert "ATOMDBRQ" not in header and "ATOMDBAC" not in header
        assert header["SPCBACK"] == "pyatomdb"
        parameter_names = tuple(str(value).strip() for value in hdul["PARAMETERS"].data["NAME"])
        assert parameter_names == ("v_shock", "beta", "tau", "scale_H", "scale_He")
        assert len(data) == template.grid.size()
        expected_paramval = np.asarray(
            [
                [values[name] for name in template.parameter_names]
                for values in template.grid.iter_parameter_values()
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(data["PARAMVAL"], expected_paramval)


def test_written_schema_matches_v0_1_0_heasp_contract(tmp_path):
    _, template, _, path = _write_valid_table(tmp_path)

    with fits.open(path, checksum=True) as hdul:
        assert tuple(hdu.name for hdu in hdul) == ("PRIMARY", "PARAMETERS", "ENERGIES", "SPECTRA")
        assert "CHECKSUM" not in hdul[0].header
        assert [column.format for column in hdul["PARAMETERS"].columns] == [
            "12A",
            "12A",
            "J",
            "E",
            "E",
            "E",
            "E",
            "E",
            "E",
            "J",
            "PE(2)",
        ]
        assert [column.format for column in hdul["ENERGIES"].columns] == ["D", "D"]
        assert [column.format for column in hdul["SPECTRA"].columns] == ["3E", "2E", "2E", "2E"]
        assert hdul["SPECTRA"].header["TDIM1"] == "(3)"
        assert hdul["SPECTRA"].header["TDIM2"] == "(2)"
        assert hdul["PARAMETERS"].header["NINTPARM"] == 3
        assert hdul["PARAMETERS"].header["NADDPARM"] == 2
        for hdu in hdul[1:]:
            assert hdu.verify_checksum() == 1
            assert hdu.verify_datasum() == 1


def test_import_does_not_require_headas_or_heasp(tmp_path):
    env = dict(os.environ)
    env.pop("HEADAS", None)
    env["PYTHONPATH"] = str(Path(__file__).parents[2] / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from iontenp.table_model.astropy import AstropyTableWriter; print(AstropyTableWriter.__name__)",
        ],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "AstropyTableWriter"


def test_validate_written_table_rejects_header_mismatch(tmp_path):
    writer, template, records, path = _write_valid_table(tmp_path)
    with fits.open(path, mode="update") as hdul:
        hdul[0].header["NEBIN"] = 999
        hdul.flush()

    with pytest.raises(ValueError, match="NEBIN"):
        writer.validate_written_table(
            path=path,
            template=template,
            records=records,
            model_name="grid_contract",
            spectrum_kind="continuum",
        )


def test_validate_written_table_rejects_energy_grid_mismatch(tmp_path):
    writer, template, records, path = _write_valid_table(tmp_path)
    with fits.open(path, mode="update") as hdul:
        hdul["ENERGIES"].data["ENERG_LO"][0] = 9.9
        hdul.flush()

    with pytest.raises(ValueError, match="ENERGIES ENERG_LO mismatch"):
        writer.validate_written_table(
            path=path,
            template=template,
            records=records,
            model_name="grid_contract",
            spectrum_kind="continuum",
        )


def test_validate_written_table_rejects_missing_required_hdu(tmp_path):
    writer, template, records, path = _write_valid_table(tmp_path)
    broken_path = tmp_path / "missing_spectra.mod"
    shutil.copy(path, broken_path)
    with fits.open(broken_path, mode="update") as hdul:
        del hdul[hdul.index_of("SPECTRA")]
        hdul.flush()

    with pytest.raises(ValueError, match="Required HDU 'SPECTRA' is missing"):
        writer.validate_written_table(
            path=broken_path,
            template=template,
            records=records,
            model_name="grid_contract",
            spectrum_kind="continuum",
        )


def test_validate_written_table_rejects_wrong_paramval_order(tmp_path):
    writer, template, records, path = _write_valid_table(tmp_path)
    with fits.open(path, mode="update") as hdul:
        paramval = hdul["SPECTRA"].data["PARAMVAL"]
        first = paramval[0].copy()
        paramval[0] = paramval[1]
        paramval[1] = first
        hdul.flush()

    with pytest.raises(ValueError, match="SPECTRA PARAMVAL mismatch"):
        writer.validate_written_table(
            path=path,
            template=template,
            records=records,
            model_name="grid_contract",
            spectrum_kind="continuum",
        )


def test_validate_written_table_rejects_collapsed_stored_axis(tmp_path):
    writer, template, records, path = _write_valid_table(tmp_path)
    with fits.open(path, mode="update") as hdul:
        parameters_hdu = hdul["PARAMETERS"]
        columns = []
        for column in parameters_hdu.columns:
            array = parameters_hdu.data[column.name]
            if column.name == "VALUE":
                array = [np.asarray(values).copy() for values in array]
                array[2][1] = array[2][0]
            columns.append(
                fits.Column(
                    name=column.name,
                    format=column.format,
                    unit=column.unit,
                    array=array,
                )
            )
        replacement_parameters = fits.BinTableHDU.from_columns(
            columns,
            header=parameters_hdu.header,
            name="PARAMETERS",
        )
        replacement_parameters.add_checksum(override_datasum=True)
        hdul[hdul.index_of("PARAMETERS")] = replacement_parameters
        hdul.flush()

    with pytest.raises(ValueError, match="PARAMETERS VALUE for 'tau'.*strictly increasing"):
        writer.validate_written_table(
            path=path,
            template=template,
            records=records,
            model_name="grid_contract",
            spectrum_kind="continuum",
        )


@pytest.mark.parametrize(
    ("column", "message"),
    [
        ("PARAMVAL", "SPECTRA PARAMVAL"),
        ("INTPSPEC", "SPECTRA INTPSPEC"),
        ("ADDSP001", "SPECTRA ADDSP001"),
    ],
)
def test_validate_written_table_rejects_non_finite_stored_spectrum_data(
    tmp_path,
    column,
    message,
):
    writer, template, records, path = _write_valid_table(tmp_path)
    with fits.open(path, mode="update") as hdul:
        hdul["SPECTRA"].data[column][0, 0] = np.nan
        hdul.flush()

    with pytest.raises(ValueError, match=rf"{message}.*non-finite"):
        writer.validate_written_table(
            path=path,
            template=template,
            records=records,
            model_name="grid_contract",
            spectrum_kind="continuum",
        )


def test_validate_written_table_rejects_wrong_addsp_column_count(tmp_path):
    writer, template, records, path = _write_valid_table(tmp_path)
    broken_path = tmp_path / "missing_addsp.mod"
    shutil.copy(path, broken_path)
    with fits.open(broken_path, mode="update") as hdul:
        spectra_hdu = hdul["SPECTRA"]
        columns = []
        for column in spectra_hdu.columns:
            if column.name == "ADDSP002":
                continue
            columns.append(
                fits.Column(
                    name=column.name,
                    format=column.format,
                    array=spectra_hdu.data[column.name],
                )
            )
        replacement_spectra = fits.BinTableHDU.from_columns(
            columns,
            header=spectra_hdu.header,
            name="SPECTRA",
        )
        hdul[hdul.index_of("SPECTRA")] = replacement_spectra
        hdul.flush()

    with pytest.raises(ValueError, match="SPECTRA columns mismatch"):
        writer.validate_written_table(
            path=broken_path,
            template=template,
            records=records,
            model_name="grid_contract",
            spectrum_kind="continuum",
        )


def test_write_table_rejects_missing_records(tmp_path):
    template = _template()
    records = _records(template)[:-1]
    writer = AstropyTableWriter()

    with pytest.raises(ValueError, match="Record count must match template grid size"):
        writer.write_table(
            template=template,
            records=records,
            output_dir=tmp_path,
            model_name="missing",
            spectrum_kind="continuum",
            overwrite=True,
        )


def test_write_table_rejects_extra_records(tmp_path):
    template = _template()
    records = _records(template)
    records.append(records[0])
    writer = AstropyTableWriter()

    with pytest.raises(ValueError, match="Record count must match template grid size"):
        writer.write_table(
            template=template,
            records=records,
            output_dir=tmp_path,
            model_name="extra",
            spectrum_kind="continuum",
            overwrite=True,
        )


def test_write_table_rejects_reordered_records(tmp_path):
    template = _template()
    records = _records(template)
    records[0], records[1] = records[1], records[0]
    writer = AstropyTableWriter()

    with pytest.raises(ValueError, match="without missing, duplicate, or reordered"):
        writer.write_table(
            template=template,
            records=records,
            output_dir=tmp_path,
            model_name="reordered",
            spectrum_kind="continuum",
            overwrite=True,
        )


def test_write_table_rejects_duplicate_parameter_tuple(tmp_path):
    template = _template()
    records = _records(template)
    records[1] = records[0]
    writer = AstropyTableWriter()

    with pytest.raises(ValueError, match="without missing, duplicate, or reordered"):
        writer.write_table(
            template=template,
            records=records,
            output_dir=tmp_path,
            model_name="duplicate",
            spectrum_kind="continuum",
            overwrite=True,
        )


def test_element_fraction_initial_ionization_writes_a_label_card(tmp_path):
    base = _template()
    template = replace(
        base,
        metadata={
            **dict(base.metadata),
            "initial_ionization": {"H": [0.0, 1.0], "He": [0.0, 1.0, 0.0]},
        },
    )
    path = AstropyTableWriter().write_table(
        template=template,
        records=_records(template),
        output_dir=tmp_path,
        model_name="fractions",
        spectrum_kind="continuum",
        overwrite=True,
    )
    with fits.open(path) as hdul:
        assert hdul[0].header["INITION"] == "element_fractions"


def test_header_records_physics_solver_options_and_source_commit(tmp_path):
    base = _template()
    template = replace(
        base,
        metadata={
            **dict(base.metadata),
            "physics": {
                "atomic_data": "atomdb:3.1.3",
                "electron_energy_losses": "ionization",
                "coulomb_exchange": "stage_resolved",
                "multiple_ionization": False,
            },
            "solver_options": {
                "method": "Radau",
                "rtol": 1.0e-6,
                "atol": 1.0e-11,
                "max_step": None,
                "stop_below_electron_temperature_keV": None,
                "stop_require_thermal_equilibrium_rtol": None,
                "jacobian_mode": "numerical",
                "use_jac_sparsity": None,
            },
            "software_versions": {"iontenp": "1.0.0rc1", "iontenp_source": "0123456789ab"},
        },
    )
    path = AstropyTableWriter().write_table(
        template=template,
        records=_records(template),
        output_dir=tmp_path,
        model_name="physics",
        spectrum_kind="continuum",
        overwrite=True,
    )
    with fits.open(path) as hdul:
        header = hdul[0].header
        assert header["ELOSSES"] == "ionization"
        assert header["COULEXCH"] == "stage_resolved"
        assert header["MULTION"] is False
        assert header["SOLVMETH"] == "Radau"
        assert header["RTOL"] == pytest.approx(1.0e-6)
        assert header["ATOL"] == pytest.approx(1.0e-11)
        assert header["JACMODE"] == "numerical"
        assert "MAXSTEP" not in header and "JACSPARS" not in header
        assert header["IONTSRC"] == "0123456789ab"


def test_header_records_composition_options_and_evolution_provenance(tmp_path):
    template = replace(
        _template(),
        metadata={
            **_template().metadata,
            "abundance": {"He": 2.0},
            "include_eebrems": True,
            "thermal_broadening": {"He": 1.5},
        },
    )
    records = _records(template)
    result_ids = [f"id{i}" for i in range(len(records))]
    for i, record in enumerate(records):
        record.metadata.update(
            evolution_result_id=result_ids[i],
            evolution_loaded_from="cache.npz" if i == 0 else None,
            evolution_atomic_data_content_digest="abc123",
            evolution_iontenp_source="0123456789ab",
        )
    path = AstropyTableWriter().write_table(
        template=template,
        records=records,
        output_dir=tmp_path,
        model_name="provenance",
        spectrum_kind="continuum",
        overwrite=True,
    )
    with fits.open(path) as hdul:
        header = hdul[0].header
        assert header["ABUNDOVR"] == "He=2"
        assert header["EEBREMS"] is True
        assert header["THBROAD"] == "He=1.5"
        assert header["ATOMDIG"] == "abc123"
        assert header["EVOIDS"] == hashlib.sha256("\n".join(result_ids).encode()).hexdigest()
        assert header["EVOCACHE"] == 1
        assert header["EVOSRC"] == "0123456789ab"


def test_header_marks_solar_abundance_and_refuses_mixed_atomic_data(tmp_path):
    template = replace(_template(), metadata={**_template().metadata, "abundance": None})
    records = _records(template)
    path = AstropyTableWriter().write_table(
        template=template,
        records=records,
        output_dir=tmp_path,
        model_name="solar",
        spectrum_kind="continuum",
        overwrite=True,
    )
    with fits.open(path) as hdul:
        assert hdul[0].header["ABUNDOVR"] == "none"
        assert "ATOMDIG" not in hdul[0].header
    records[0].metadata["evolution_atomic_data_content_digest"] = "abc"
    records[1].metadata["evolution_atomic_data_content_digest"] = "def"
    with pytest.raises(ValueError, match="uniform"):
        AstropyTableWriter().write_table(
            template=template,
            records=records,
            output_dir=tmp_path,
            model_name="mixed",
            spectrum_kind="continuum",
            overwrite=True,
        )
