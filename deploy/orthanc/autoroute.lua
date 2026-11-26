-- Forward every new CR/DX instance stored in Orthanc to XrayTarteeb.
-- Orthanc stays the system of record; XrayTarteeb only receives a copy.
function OnStoredInstance(instanceId, tags, metadata, origin)
  if origin['RequestOrigin'] ~= 'Lua' then
    local modality = tags['Modality']
    if modality == 'CR' or modality == 'DX' then
      SendToModality(instanceId, 'xrt')
    end
  end
end
