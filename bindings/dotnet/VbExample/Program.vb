Imports PrimeJpeg

' Encodes a gradient losslessly from Visual Basic and checks it decodes to the same samples.
Module Program
    Function Main() As Integer
        Dim samples(64 * 48 * 3 - 1) As Byte
        For i = 0 To samples.Length - 1
            samples(i) = CByte((i * 7) Mod 256)
        Next
        Dim file = Document.Encode(samples, 64, 48, 3, 8, 0, False, True, New EncodeOptions With {.Lossless = True})
        Using doc = Document.Open(file)
            Dim back = doc.Decode(New DecodeOptions With {.Colour = False})
            Dim same = back.Samples.SequenceEqual(samples)
            Console.WriteLine($"Visual Basic: {doc.Info.Width}x{doc.Info.Height}, lossless round trip {If(same, "exact", "DIFFERS")}")
            Return If(same, 0, 1)
        End Using
    End Function
End Module
